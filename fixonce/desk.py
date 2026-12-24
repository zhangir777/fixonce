"""The support desk: agents work on tickets, people approve what the team remembers."""

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from .brains import BrainError, make_brain
from .fixes import Fix, redact
from .memory import Memory, MemoryFailure
from .world import DIAGNOSTICS, Environment, Ticket, search_docs

MAX_STEPS = 12


@dataclass
class Run:
    """Everything that happened to one ticket."""

    ticket: Ticket
    agent_id: str
    status: str = "open"  # open, working, resolved, needs_human, failed
    trace: list[dict] = field(default_factory=list)
    steps: int = 0  # tool calls after the memory lookup
    wrong_actions: int = 0
    tokens: int = 0
    seconds: float = 0.0
    reused: dict | None = None  # {"id", "learned_from"} of the fix that solved it
    escalation: dict | None = None
    escalated: bool = False
    conv: str = ""

    def note(self, tool: str, result: str, why: str = "", args: dict | None = None) -> None:
        self.trace.append({"tool": tool, "args": args or {}, "why": why, "result": result})

    def public(self) -> dict:
        data = asdict(self)
        data["ticket"].pop("issue")  # ground truth stays out of the UI
        return data


@dataclass
class Draft:
    fix: Fix
    memory_id: str
    agent_id: str
    conv: str
    ticket_id: str


class Desk:
    def __init__(self, memory: Memory, tickets: list[Ticket], brain: Callable = make_brain):
        self.memory, self.brain = memory, brain
        self.runs = {t.id: Run(t, f"{t.channel}-agent") for t in tickets}
        self.envs = {t.id: Environment(t) for t in tickets}
        self.drafts: dict[str, Draft] = {}
        self.approved: list[dict] = []

    async def load_shared(self) -> None:
        """Show what the team already knew before this session."""
        self.approved = [{**asdict(fix), "approved_by": ""} for fix in await self.memory.shared()]

    async def solve(self, ticket_id: str) -> Run:
        run, env = self.runs[ticket_id], self.envs[ticket_id]
        if run.status not in ("open", "failed"):
            raise ValueError(f"{ticket_id} is {run.status}")
        run.status, run.trace, run.steps = "working", [], 0
        started, brain = time.perf_counter(), self.brain()
        try:
            await self._solve(run, env, brain)
        except BrainError as e:
            run.status = "failed"
            run.note("error", str(e))
        finally:
            if run.status == "working":
                run.status = "failed"
            run.wrong_actions = len(env.failed_actions)
            run.tokens = brain.tokens_in + brain.tokens_out
            run.seconds = round(time.perf_counter() - started, 2)
        await self._record(run, brain)
        return run

    async def _solve(self, run: Run, env: Environment, brain) -> None:
        ticket = run.ticket
        hits = await self._recall(run)
        by_action = {h.fix.action: h.fix for h in hits}
        await brain.start(ticket, hits)
        checked, replaced, result = False, "", None
        while run.steps < MAX_STEPS:
            step = await brain.next(result)
            run.steps += 1
            if step.tool == "escalate":
                run.status, run.escalated = "needs_human", True
                run.escalation = {k: str(step.args.get(k, "")) for k in ("question", "evidence")}
                run.note("escalate", run.escalation["question"], step.why, step.args)
                return
            action = str(step.args.get("action", ""))
            if step.tool in DIAGNOSTICS:
                result, checked = env.diagnose(step.tool), True
            elif step.tool == "search_docs":
                result = await self._docs(run, str(step.args.get("query", ticket.text)))
            elif step.tool != "apply_fix":
                result = f"Unknown tool {step.tool}"
            elif not checked:
                result = "Refused: run a check first. Nothing was changed."
            elif action.startswith("runbook:") and action not in by_action:
                result = "Refused: this runbook is not in the team memory. Nothing was changed."
            else:
                result = env.apply(action)
                if result.startswith("RETIRED") and action in by_action:
                    replaced = by_action[action].id
            run.note(step.tool, result, step.why, step.args)
            if env.resolved:
                run.status = "resolved"
                if known := by_action.get(action):
                    run.reused = {"id": known.id, "learned_from": known.learned_from}
                else:
                    await self._learn(run, brain, action, replaced)
                return
        run.status, run.escalated = "needs_human", True
        run.escalation = {"question": f"No fix after {MAX_STEPS} steps", "evidence": ""}

    async def _recall(self, run: Run) -> list:
        """The lookup is done by code, so an agent cannot forget to do it."""
        ticket = run.ticket
        try:
            run.conv = await self.memory.open_conversation(run.agent_id, ticket.id, ticket.text)
            hits = await self.memory.search(redact(ticket.text), run.agent_id, run.conv)
        except MemoryFailure as e:
            run.note("memory_search", f"Memory is unavailable: {e}")
            return []
        found = [f"{h.fix.id} {h.fix.title} (score {h.score})" for h in hits]
        run.note("memory_search", "\n".join(found) or "Nothing known about this yet.")
        return hits

    async def _docs(self, run: Run, query: str) -> str:
        query = redact(query)
        try:
            return await self.memory.docs(query, run.agent_id, run.conv)
        except MemoryFailure:
            return search_docs(query)  # the same articles, from disk

    async def _learn(self, run: Run, brain, action: str, replaced: str) -> None:
        fields = await brain.summarize()
        fix = Fix(
            title=str(fields.get("title") or action),
            symptoms=str(fields.get("symptoms") or run.ticket.text),
            root_cause=str(fields.get("root_cause", "")),
            confirm_first=str(fields.get("confirm_first", "")),
            action=action,
            learned_from=f"{run.ticket.id} by {run.agent_id}",
            supersedes=replaced,
        )
        await self._save(run, fix)

    async def _save(self, run: Run, fix: Fix) -> Draft | None:
        try:
            memory_id = await self.memory.save_draft(fix, run.agent_id, run.conv)
        except MemoryFailure as e:
            run.note("memory_add", f"Not saved: {e}")
            return None
        draft = Draft(
            Fix.from_text(fix.to_text()), memory_id, run.agent_id, run.conv, run.ticket.id
        )
        self.drafts[fix.id] = draft
        run.note("memory_add", f"Private draft {fix.id}, waits for approval")
        return draft

    async def approve(self, fix_id: str, person: str) -> None:
        draft = self.drafts[fix_id]
        await self.memory.approve(draft.memory_id, draft.agent_id, draft.conv)
        del self.drafts[fix_id]
        self.approved.append({**asdict(draft.fix), "approved_by": person})
        self.runs[draft.ticket_id].note(
            "memory_promote", f"{fix_id} is shared, approved by {person}"
        )

    def reject(self, fix_id: str, person: str) -> None:
        draft = self.drafts.pop(fix_id)
        self.runs[draft.ticket_id].note("rejected", f"{fix_id} stays private, decided by {person}")

    async def human_fix(self, ticket_id: str, action: str, note: str, person: str) -> bool:
        """A specialist repairs an escalated ticket, and the repair becomes team memory."""
        run, env = self.runs[ticket_id], self.envs[ticket_id]
        if run.status != "needs_human":
            raise ValueError(f"{ticket_id} is {run.status}")
        result = env.apply(action)
        run.note("human_fix", result, note, {"action": action, "person": person})
        if not env.resolved:
            return False
        run.status = "resolved"
        fix = Fix(
            title=note.split(". ")[0][:90] or action,
            symptoms=run.ticket.text,
            root_cause=note,
            confirm_first=run.escalation["evidence"],
            action=action,
            learned_from=f"{ticket_id} by {person} (human)",
        )
        if draft := await self._save(run, fix):
            await self.approve(draft.fix.id, person)
        return True

    async def _record(self, run: Run, brain) -> None:
        """Keep the full reasoning trail next to the memory, so a decision can be explained."""
        if not run.conv:
            return
        plan = [f"{t['tool']}: {t['result'].splitlines()[0]}" for t in run.trace]
        why = " / ".join(t["why"] for t in run.trace if t["why"])
        try:
            await self.memory.log(
                run.conv, run.agent_id, redact(run.ticket.text), run.status, redact(why), plan
            )
            if run.tokens:
                await self.memory.track_tokens(
                    run.conv, brain.model, brain.tokens_in, brain.tokens_out
                )
        except MemoryFailure as e:
            run.note("conversation_log", f"Not saved: {e}")
