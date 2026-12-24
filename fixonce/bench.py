"""Same tickets twice: with shared memory and without it."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from .brains import make_brain
from .desk import Desk, Run
from .memory import LocalMemory, Memory, NoMemory
from .world import ISSUES, Ticket, load_tickets

APPROVER = "simulated approver"
SPECIALIST = "simulated specialist"


@dataclass
class Result:
    runs: list[Run]
    repeat: list[bool]  # was this fault seen before in this run?


def sample(faults: int | None) -> list[Ticket]:
    """All tickets, or the first two tickets of each of the first N faults."""
    tickets = load_tickets()
    if faults is None:
        return tickets
    chosen = list(dict.fromkeys(t.issue for t in tickets))[:faults]
    count = Counter()
    picked = []
    for t in tickets:
        count[t.issue] += 1
        if t.issue in chosen and count[t.issue] <= 2:
            picked.append(t)
    return picked


async def play(memory: Memory, offline: bool, faults: int | None = None, say=lambda _: None):
    tickets = sample(faults)
    desk = Desk(memory, tickets, lambda: make_brain(offline))
    seen: set[str] = set()
    repeat = []
    for t in tickets:
        run = await desk.solve(t.id)
        repeat.append(t.issue in seen)
        seen.add(t.issue)
        for fix_id in list(desk.drafts):
            await desk.approve(fix_id, APPROVER)
        if run.status == "needs_human":
            issue = ISSUES[t.issue]
            await desk.human_fix(t.id, issue.action, issue.human_note or "Known cause.", SPECIALIST)
        source = f"reused {run.reused['id']}" if run.reused else ""
        say(f"{t.id} {run.status:9} {run.steps:2} steps {run.tokens:6} tokens {source}")
        if run.status == "failed":
            error = run.trace[-1]["result"]
            say(f"  {error[:300]}")
            if "HTTP 429" in error:
                raise SystemExit("Stopped: the model limit is used up. No report was written.")
    return Result(list(desk.runs.values()), repeat)


def summary(result: Result) -> dict:
    def block(runs: list[Run]) -> dict:
        if not runs:
            return {}
        return {
            "tickets": len(runs),
            "solved_by_agent": sum(r.status == "resolved" and not r.escalated for r in runs),
            "escalated": sum(r.escalated for r in runs),
            "failed": sum(r.status == "failed" for r in runs),
            "wrong_actions": sum(r.wrong_actions for r in runs),
            "steps": round(mean(r.steps for r in runs), 2),
            "tokens": round(mean(r.tokens for r in runs)),
            "seconds": round(mean(r.seconds for r in runs), 2),
        }

    pairs = list(zip(result.runs, result.repeat, strict=True))
    return {
        "all": block(result.runs),
        "first": block([r for r, again in pairs if not again]),
        "repeat": block([r for r, again in pairs if again]),
        "reused": sum(r.reused is not None for r in result.runs),
        "reused_from_another_agent": sum(
            r.reused is not None and r.agent_id not in r.reused["learned_from"] for r in result.runs
        ),
    }


ROWS = ("tickets", "solved_by_agent", "escalated", "failed", "wrong_actions", "steps", "tokens")


def to_markdown(model: str, memory_name: str, on: dict, off: dict) -> str:
    lines = [
        f"Model: `{model}`. Memory: `{memory_name}`. Approver and specialist are simulated.",
        "",
        "| | repeats, memory on | repeats, memory off | all, memory on | all, memory off |",
        "|---|---|---|---|---|",
    ]
    cells = [on["repeat"], off["repeat"], on["all"], off["all"]]
    for row in (*ROWS, "seconds"):
        label = row.replace("_", " ") + (" (mean)" if row in ("steps", "tokens", "seconds") else "")
        lines.append(f"| {label} | " + " | ".join(str(c.get(row, "")) for c in cells) + " |")
    lines += [
        "",
        f"Fixes reused: {on['reused']}, of them learned by another agent or a person: "
        f"{on['reused_from_another_agent']}.",
    ]
    return "\n".join(lines) + "\n"


async def benchmark(memory: Memory | None, offline: bool, faults: int | None, out: Path) -> str:
    memory = memory or LocalMemory()
    print("Memory on")
    on = summary(await play(memory, offline, faults, print))
    print("Memory off")
    off = summary(await play(NoMemory(), offline, faults, print))
    model = make_brain(offline).model
    report = to_markdown(model, memory.name, on, off)
    out.mkdir(parents=True, exist_ok=True)
    name = "benchmark-offline" if offline else "benchmark-llm"
    (out / f"{name}.md").write_text(report, "utf-8", newline="\n")
    data = {"model": model, "memory": memory.name, "on": on, "off": off}
    (out / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n", "utf-8", newline="\n")
    await memory.save_report(f"{name}.md", report)
    return report
