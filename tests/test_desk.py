import pytest

from fixonce.brains import RuleBrain, Step
from fixonce.desk import MAX_STEPS, Desk
from fixonce.memory import LocalMemory, MemoryFailure
from fixonce.world import load_tickets


class Scripted:
    """A brain that plays fixed steps and keeps what the desk answered."""

    model, tokens_in, tokens_out = "scripted", 0, 0

    def __init__(self, *steps):
        self.steps, self.results = list(steps), []

    async def start(self, ticket, hits):
        pass

    async def next(self, result):
        self.results.append(result)
        return self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]

    async def summarize(self):
        return {}


def scripted(*steps):
    brain = Scripted(*steps)
    return brain, Desk(LocalMemory(), load_tickets(), lambda: brain)


async def approve_all(desk):
    for fix_id in list(desk.drafts):
        await desk.approve(fix_id, "Dana")


async def test_second_agent_reuses_the_first_agents_fix(desk):
    first = await desk.solve("T-001")
    assert (first.status, first.reused) == ("resolved", None)
    await approve_all(desk)
    second = await desk.solve("T-020")
    assert second.agent_id != first.agent_id
    assert second.reused["learned_from"] == "T-001 by web-agent"
    assert second.steps < first.steps


async def test_unapproved_fix_is_not_used_by_other_agents(desk):
    await desk.solve("T-001")
    assert (await desk.solve("T-020")).reused is None


async def test_rejected_draft_is_never_shared(desk):
    await desk.solve("T-001")
    desk.reject(next(iter(desk.drafts)), "Dana")
    assert desk.drafts == {}
    assert await desk.memory.shared() == []


async def test_human_repair_flows_back_to_the_agents(desk):
    run = await desk.solve("T-009")
    assert run.status == "needs_human"
    assert not await desk.human_fix("T-009", "clear_label_cache", "A guess", "Ivan")
    assert run.status == "needs_human"
    assert await desk.human_fix("T-009", "runbook:RB-417", "Old tariff table. Reload it.", "Ivan")
    repeat = await desk.solve("T-012")
    assert repeat.status == "resolved"
    assert repeat.reused["learned_from"] == "T-009 by Ivan (human)"


async def test_supersedes_is_recorded_when_a_known_fix_is_retired():
    brain, desk = scripted(
        Step("check_logs", {}, ""), Step("apply_fix", {"action": "resync_webhook_secret"}, "")
    )
    await desk.solve("T-002")
    await approve_all(desk)
    brain.steps = [
        Step("check_logs", {}, ""),
        Step("apply_fix", {"action": "resync_webhook_secret"}, ""),
        Step("apply_fix", {"action": "reissue_signing_key"}, ""),
    ]
    run = await desk.solve("T-022")
    assert run.status == "resolved"
    draft = next(iter(desk.drafts.values()))
    assert draft.fix.supersedes == desk.approved[0]["id"]


async def test_repair_before_a_check_is_refused():
    brain, desk = scripted(
        Step("apply_fix", {"action": "clear_label_cache"}, ""),
        Step("check_logs", {}, ""),
        Step("apply_fix", {"action": "clear_label_cache"}, ""),
    )
    run = await desk.solve("T-001")
    assert brain.results[1].startswith("Refused: run a check first")
    assert (run.status, run.steps) == ("resolved", 3)


async def test_guessed_runbook_is_refused():
    brain, desk = scripted(
        Step("check_logs", {}, ""),
        Step("apply_fix", {"action": "runbook:RB-417"}, ""),
        Step("escalate", {"question": "What is C-88?"}, ""),
    )
    run = await desk.solve("T-009")
    assert "not in the team memory" in brain.results[2]
    assert run.status == "needs_human"


async def test_endless_agent_is_stopped():
    _, desk = scripted(Step("check_logs", {}, ""))
    run = await desk.solve("T-001")
    assert (run.status, run.steps) == ("needs_human", MAX_STEPS)


async def test_tickets_are_solved_when_memory_is_down():
    class Down(LocalMemory):
        async def _fail(self, *args):
            raise MemoryFailure("timeout")

        open_conversation = search = save_draft = docs = _fail

    desk = Desk(Down(), load_tickets(), RuleBrain)
    run = await desk.solve("T-001")
    assert run.status == "resolved"
    assert "Memory is unavailable" in run.trace[0]["result"]
    assert desk.drafts == {}


async def test_ticket_is_not_solved_twice(desk):
    await desk.solve("T-001")
    with pytest.raises(ValueError):
        await desk.solve("T-001")
