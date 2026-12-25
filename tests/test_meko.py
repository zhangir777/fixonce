"""MekoMemory against a small local MCP server.

The arguments and replies are copied from calls to the real service in December 2026.
"""

import asyncio
import base64
import json
import socket

import pytest
from mcp.server.mcpserver import MCPServer
from test_fixes import make

from fixonce.brains import RuleBrain
from fixonce.desk import Desk
from fixonce.meko import MekoMemory, _find, _hits
from fixonce.memory import Hit, MemoryFailure, words
from fixonce.world import load_tickets


class FakeMeko:
    def __init__(self):
        self.memories: dict[str, str] = {}
        self.knowledge = [("Section: Labels\nArticle about labels", {})]
        self.messages, self.artifacts, self.datapacks = [], {}, set()
        self.server = MCPServer("fake-meko")
        for tool in (
            self.conversation_create,
            self.conversation_add_message,
            self.memory_add,
            self.memory_promote,
            self.knowledgebase_search,
            self.artifact_put,
        ):
            self.server.tool()(tool)

    def conversation_create(
        self, agent_id: str, session_id: str, title: str, datapack_id: str
    ) -> dict:
        self.datapacks.add(datapack_id)
        return {"data": {"conversation_id": f"conv-{session_id}"}}

    def conversation_add_message(
        self,
        conversation_id: str,
        agent_id: str,
        input: str,
        output: str,
        reasoning: str,
        plan: list[str],
        datapack_id: str,
    ) -> dict:
        self.messages.append((conversation_id, output, plan))
        return {"ok": True}

    def memory_add(
        self, text: str, conversation_id: str, agent_id: str, metadata: str, datapack_id: str
    ) -> dict:
        json.loads(metadata)
        memory_id = f"m{len(self.memories)}"
        self.memories[memory_id] = text
        return {"results": [{"id": memory_id, "memory": text, "event": "ADD"}]}

    def memory_promote(
        self, conversation_id: str, memory_ids: list[str], agent_id: str, datapack_id: str
    ) -> dict:
        known = [i for i in memory_ids if i in self.memories]
        for i in known:
            self.knowledge.append((self.memories.pop(i), {"source": "memory", "memory_id": i}))
        missing = [i for i in memory_ids if i not in known]
        return {"inserted_ids": known, "updated_ids": [], "not_found_ids": missing}

    def knowledgebase_search(
        self, query: str, conversation_id: str, agent_id: str, limit: int, datapack_id: str
    ) -> dict:
        asked = set(words(query))
        rows = [
            {
                "chunk_text": text,
                "metadata_filters": filters,
                "rerank_score": min(1, len(asked & set(words(text))) / 6),
            }
            for text, filters in self.knowledge
        ]
        rows.sort(key=lambda r: -r["rerank_score"])
        return {"results": rows[:limit], "count": len(rows[:limit])}

    def artifact_put(
        self,
        filename: str,
        content_base64: str,
        content_type: str,
        conversation_id: str,
        agent_id: str,
        datapack_id: str,
    ) -> dict:
        self.artifacts[filename] = base64.b64decode(content_base64).decode()
        return {"ok": True}


@pytest.fixture
async def meko():
    fake = FakeMeko()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = asyncio.create_task(fake.server.run_streamable_http_async(host="127.0.0.1", port=port))
    memory = MekoMemory("test-key", "dp-1", f"http://127.0.0.1:{port}/mcp")
    for _ in range(50):
        try:
            _, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.close()
            break
        except OSError:
            await asyncio.sleep(0.1)
    await memory.connect()
    yield memory, fake
    await memory.close()
    server.cancel()
    await asyncio.gather(server, return_exceptions=True)


async def test_fix_travels_between_agents(meko):
    memory, fake = meko
    desk = Desk(memory, load_tickets(), RuleBrain)
    await desk.solve("T-001")
    await desk.approve(next(iter(desk.drafts)), "Dana")
    run = await desk.solve("T-020")
    assert run.reused["learned_from"] == "T-001 by web-agent"
    assert [m[1] for m in fake.messages] == ["resolved", "resolved"]
    assert fake.datapacks == {"dp-1"}


async def test_draft_is_not_found_until_approved(meko):
    memory, _ = meko
    memory_id = await memory.save_draft(make(), "a", "c")
    assert await memory.search("labels print blank", "b", "c") == []
    await memory.approve(memory_id, "a", "c")
    assert [h.memory_id for h in await memory.search("labels print blank", "b", "c")] == [memory_id]
    assert await memory.search("charged twice this month", "b", "c") == []


async def test_docs_and_report(meko):
    memory, fake = meko
    await memory.approve(await memory.save_draft(make(), "a", "c"), "a", "c")
    assert await memory.docs("labels", "a", "c") == "Section: Labels\nArticle about labels"
    await memory.save_report("report.md", "# Report")
    assert fake.artifacts == {"report.md": "# Report"}


async def test_approving_an_unknown_memory_is_an_error(meko):
    memory, _ = meko
    with pytest.raises(MemoryFailure, match="not found"):
        await memory.approve("missing", "a", "c")


async def test_no_server():
    with pytest.raises(MemoryFailure, match="cannot connect"):
        await MekoMemory("k", "dp", "http://127.0.0.1:9/mcp").connect()


def test_reply_parsing():
    fix = make()
    article = {"chunk_text": "Section: Labels", "metadata_filters": {}, "rerank_score": 0.9}
    row = {
        "chunk_text": fix.to_text(),
        "metadata_filters": {"memory_id": "m1"},
        "rerank_score": 0.8,
    }
    assert _find({"meta": {"id": "inner"}, "id": "outer"}, "id") == "outer"
    assert _hits([article, row]) == [Hit(fix, 0.8, "m1")]
