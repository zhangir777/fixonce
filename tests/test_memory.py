import pytest
from test_fixes import make

from fixonce.memory import LocalMemory, MemoryFailure, NoMemory


async def test_draft_is_private_until_approved():
    memory = LocalMemory()
    memory_id = await memory.save_draft(make(), "web-agent", "c1")
    query = "all labels print blank"
    assert await memory.search(query, "phone-agent", "c2") == []
    assert len(await memory.search(query, "web-agent", "c2")) == 1
    await memory.approve(memory_id, "web-agent", "c1")
    assert len(await memory.search(query, "phone-agent", "c2")) == 1
    assert len(await memory.shared()) == 1


async def test_unrelated_question_finds_nothing():
    memory = LocalMemory()
    await memory.approve(await memory.save_draft(make(), "a", "c"), "a", "c")
    assert await memory.search("I was charged twice this month", "a", "c") == []


async def test_newer_fix_hides_the_one_it_replaced():
    memory = LocalMemory()
    old = make()
    new = make(action="set_printer_profile", supersedes=old.id)
    for fix in (old, new):
        await memory.approve(await memory.save_draft(fix, "a", "c"), "a", "c")
    hits = await memory.search("labels print blank", "a", "c")
    assert [h.fix.id for h in hits] == [new.id]


async def test_approving_an_unknown_memory_is_an_error():
    with pytest.raises(MemoryFailure):
        await LocalMemory().approve("mem-nothing", "a", "c")


async def test_memory_survives_a_restart(tmp_path):
    first = LocalMemory(tmp_path / "m.db")
    await first.approve(await first.save_draft(make(), "a", "c"), "a", "c")
    await first.close()
    assert len(await LocalMemory(tmp_path / "m.db").shared()) == 1


async def test_control_group_never_remembers():
    memory = NoMemory()
    await memory.approve(await memory.save_draft(make(), "a", "c"), "a", "c")
    assert await memory.search("labels print blank", "a", "c") == []
