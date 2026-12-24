"""MekoMemory against a small local MCP server with the documented tool names and arguments.

Meko does not document what the tools return, so the shapes below are assumptions.
"""

import asyncio
import base64
import socket

import pytest
from mcp.server.mcpserver import MCPServer
from test_fixes import make

from fixonce.brains import RuleBrain
from fixonce.desk import Desk
from fixonce.meko import MekoMemory, _find, _hits
from fixonce.memory import MemoryFailure
from fixonce.world import load_tickets


class FakeMeko:
    def __init__(self):
        self.memories: dict[str, dict] = {}
        self.messages, self.artifacts, self.datapacks = [], {}, set()
        self.server = MCPServer("fake-meko")
        for tool in (
            self.conversation_create,
            self.conversation_add_message,
            self.memory_add,
            self.memory_search,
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
        self, text: str, conversation_id: str, agent_id: str, metadata: dict, datapack_id: str
    ) -> dict:
        memory_id = f"m{len(self.memories)}"
        self.memories[memory_id] = {"text": text, "agent_id": agent_id, "shared": False}
        return {"data": {"memory_id": memory_id}}

    def memory_search(
        self, query: str, conversation_id: str, agent_id: str, limit: int, datapack_id: str
    ) -> dict:
        asked = set(query.lower().split())
        found = [
            {"id": k, "memory": m["text"], "score": len(asked & set(m["text"].lower().split()))}
            for k, m in self.memories.items()
            if m["shared"] or m["agent_id"] == agent_id
        ]
        return {"results": [f for f in found if f["score"] > 3][:limit]}

    def memory_promote(
        self, conversation_id: str, memory_ids: list[str], agent_id: str, datapack_id: str
    ) -> dict:
        if memory_ids[0] not in self.memories:
            return {"data": None, "error": {"code": "not_found", "message": "no such memory"}}
        for memory_id in memory_ids:
            self.memories[memory_id]["shared"] = True
        return {"data": "ok", "error": None}

    def knowledgebase_search(
        self, query: str, conversation_id: str, agent_id: str, limit: int, datapack_id: str
    ) -> dict:
        return {"results": [{"text": "Article about labels"}]}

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


async def test_docs_and_report(meko):
    memory, fake = meko
    assert "Article about labels" in await memory.docs("labels", "a", "c")
    await memory.save_report("report.md", "# Report")
    assert fake.artifacts == {"report.md": "# Report"}


async def test_error_inside_a_normal_reply_is_an_error(meko):
    memory, _ = meko
    with pytest.raises(MemoryFailure, match="not_found"):
        await memory.approve("missing", "a", "c")


async def test_no_server():
    with pytest.raises(MemoryFailure, match="cannot connect"):
        await MekoMemory("k", "dp", "http://127.0.0.1:9/mcp").connect()


def test_reply_parsing():
    fix = make()
    reply = {"data": {"results": [{"id": "m1", "score": 0.8, "memory": {"text": fix.to_text()}}]}}
    assert _find({"meta": {"id": "inner"}, "id": "outer"}, "id") == "outer"
    assert _hits(reply)[0].fix == fix
