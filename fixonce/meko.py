"""Shared memory in Meko (https://docs.mekodata.ai), reached over MCP and REST.

A draft is a private memory (`memory_add`). Human approval is `memory_promote`, which moves it to
the learnings that every agent in the datapack can read. The return shapes of the tools are not
documented, so replies are searched for fields instead of being read at fixed paths.
"""

import asyncio
import base64
import hashlib
import json
import os

import aiohttp
from mcp import ClientSession
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from .fixes import Fix
from .memory import Hit, MemoryFailure, current_only
from .world import DATA

MCP_URL = "https://mcp.mekodata.ai/mcp"
API_URL = "https://api.mekodata.ai/api/v1"
TIMEOUT = 30


class MekoMemory:
    name = "meko"

    def __init__(self, key: str, datapack_id: str = "", mcp_url: str = "", api_url: str = ""):
        self.key, self.datapack_id = key, datapack_id
        self.mcp_url, self.api_url = mcp_url or MCP_URL, api_url or API_URL
        self.headers = {"Authorization": f"Bearer {key}", "User-Agent": "fixonce/0.1"}
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None
        self.session: ClientSession | None = None

    @classmethod
    async def connect_from_env(cls) -> "MekoMemory":
        key = os.getenv("MEKO_API_KEY")
        if not key:
            raise SystemExit("MEKO_API_KEY is not set. See .env.example.")
        memory = cls(
            key,
            os.getenv("MEKO_DATAPACK_ID", ""),
            os.getenv("MEKO_MCP_URL", ""),
            os.getenv("MEKO_API_URL", ""),
        )
        await memory.connect()
        return memory

    async def connect(self) -> None:
        # the MCP session must be opened and closed by one task, so it gets its own
        ready = asyncio.get_running_loop().create_future()
        self._task = asyncio.create_task(self._hold_session(ready))
        await ready

    async def _hold_session(self, ready: asyncio.Future) -> None:
        try:
            async with (
                create_mcp_http_client(headers=self.headers) as http,
                streamable_http_client(self.mcp_url, http_client=http) as streams,
                ClientSession(*streams[:2]) as session,
            ):
                await session.initialize()
                self.session = session
                ready.set_result(None)
                await self._stop.wait()
        except Exception as e:
            if ready.done():
                raise
            ready.set_exception(MemoryFailure(f"cannot connect to Meko: {_reason(e)}"))
        finally:
            self.session = None

    async def close(self) -> None:
        self._stop.set()
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)

    async def _call(self, tool: str, **args):
        if self.session is None:
            raise MemoryFailure("the Meko session is closed")
        if self.datapack_id:
            args["datapack_id"] = self.datapack_id
        try:
            reply = await asyncio.wait_for(self.session.call_tool(tool, args), TIMEOUT)
        except Exception as e:
            raise MemoryFailure(f"{tool}: {_reason(e)}") from e
        text = "\n".join(c.text for c in reply.content if getattr(c, "text", None))
        if reply.is_error:
            raise MemoryFailure(f"{tool}: {text[:200]}")
        data = reply.structured_content or _parse(text)
        # some tools answer with an error object inside a normal reply
        if isinstance(data, dict) and data.get("error"):
            raise MemoryFailure(f"{tool}: {str(data['error'])[:200]}")
        return data

    async def open_conversation(self, agent_id: str, ticket_id: str, title: str) -> str:
        data = await self._call(
            "conversation_create", agent_id=agent_id, session_id=ticket_id, title=title[:80]
        )
        if conv := _find(data, "conversation_id", "id"):
            return conv
        raise MemoryFailure("conversation_create: no conversation id in the reply")

    async def log(self, conv, agent_id, asked, answered, reasoning, plan) -> None:
        await self._call(
            "conversation_add_message",
            conversation_id=conv,
            agent_id=agent_id,
            input=asked,
            output=answered,
            reasoning=reasoning,
            plan=plan,
        )

    async def track_tokens(self, conv, model, tokens_in, tokens_out) -> None:
        await self._call(
            "track_token_usage",
            conversation_id=conv,
            name="solve_ticket",
            model=model,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            total_tokens=tokens_in + tokens_out,
        )

    async def search(self, query: str, agent_id: str, conv: str) -> list[Hit]:
        data = await self._call(
            "memory_search", query=query, conversation_id=conv, agent_id=agent_id, limit=8
        )
        return current_only(_hits(data))[:3]

    async def save_draft(self, fix: Fix, agent_id: str, conv: str) -> str:
        data = await self._call(
            "memory_add",
            text=fix.to_text(),
            conversation_id=conv,
            agent_id=agent_id,
            metadata={"kind": "fix", "fix_id": fix.id, "action": fix.action},
        )
        if memory_id := _find(data, "memory_id", "id"):
            return memory_id
        found = await self._call(
            "memory_search", query=fix.id, conversation_id=conv, agent_id=agent_id, limit=8
        )
        for hit in _hits(found):
            if hit.fix.id == fix.id and hit.memory_id:
                return hit.memory_id
        raise MemoryFailure("memory_add: no memory id in the reply")

    async def approve(self, memory_id: str, agent_id: str, conv: str) -> None:
        await self._call(
            "memory_promote", conversation_id=conv, memory_ids=[memory_id], agent_id=agent_id
        )

    async def shared(self) -> list[Fix]:
        if not self.datapack_id:
            return []
        params = {"datapack_id": self.datapack_id, "scope": "learnings"}
        async with (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=TIMEOUT)) as http,
            http.get(f"{self.api_url}/memories", params=params, headers=self.headers) as r,
        ):
            if r.status >= 300:
                raise MemoryFailure(f"/memories: HTTP {r.status}")
            return [hit.fix for hit in _hits(await r.json())]

    async def docs(self, query: str, agent_id: str, conv: str) -> str:
        data = await self._call(
            "knowledgebase_search", query=query, conversation_id=conv, agent_id=agent_id, limit=2
        )
        return (data if isinstance(data, str) else json.dumps(data, ensure_ascii=False))[:2000]

    async def save_report(self, filename: str, text: str) -> None:
        conv = await self.open_conversation("benchmark", filename, "Benchmark report")
        await self._call(
            "artifact_put",
            filename=filename,
            content_base64=base64.b64encode(text.encode()).decode(),
            content_type="text/markdown",
            conversation_id=conv,
            agent_id="benchmark",
        )

    async def setup(self) -> str:
        """Create a datapack and fill its knowledge base with the help center."""
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as http:
            if not self.datapack_id:
                body = {"name": "fixonce", "description": "Verified support fixes"}
                data = await self._post(http, "/datapacks", body)
                self.datapack_id = _find(data, "datapack_id", "id") or ""
                if not self.datapack_id:
                    raise MemoryFailure("no datapack id in the reply")
            files = sorted((DATA / "kb").glob("*.md"))
            for path in files:
                await self._upload(http, path.name, path.read_bytes())
        return f"Uploaded {len(files)} articles. Add to .env: MEKO_DATAPACK_ID={self.datapack_id}"

    async def _upload(self, http: aiohttp.ClientSession, name: str, content: bytes) -> None:
        digest = hashlib.sha256(content).hexdigest()
        data = await self._post(
            http,
            f"/datapacks/{self.datapack_id}/knowledge-bases/upload-url",
            {"filename": name, "size": len(content), "content_hash": digest},
        )
        url = _find(data, "url", "upload_url")
        if not url:
            return  # the same file is already there
        form = aiohttp.FormData()
        for key, value in (_find(data, "fields", kind=dict) or {}).items():
            form.add_field(key, str(value))
        form.add_field("file", content, filename=name)
        async with http.post(url, data=form) as r:  # presigned: no Authorization header here
            if r.status >= 300:
                raise MemoryFailure(f"upload of {name}: HTTP {r.status}")

    async def _post(self, http: aiohttp.ClientSession, path: str, body: dict):
        async with http.post(self.api_url + path, json=body, headers=self.headers) as r:
            text = await r.text()
            if r.status >= 300:
                raise MemoryFailure(f"{path}: HTTP {r.status} {text[:200]}")
            return _parse(text)


def _reason(e: BaseException) -> str:
    while isinstance(e, BaseExceptionGroup):
        e = e.exceptions[0]
    return f"{type(e).__name__} {e}".strip()[:200]


def _parse(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text


def _find(data, *names: str, kind: type = str):
    """First value stored under one of the names, the outermost level first."""
    level = [data]
    while level:
        for name in names:
            for item in level:
                if isinstance(item, dict) and isinstance(item.get(name), kind) and item[name]:
                    return item[name]
        level = [
            child
            for item in level
            for child in (
                item.values() if isinstance(item, dict) else item if isinstance(item, list) else ()
            )
        ]
    return None


def _hits(data) -> list[Hit]:
    """Collect every fix in the reply, with the id and score that sit next to its text."""
    found: dict[str, Hit] = {}

    def walk(node, owner: dict) -> None:
        if isinstance(node, dict):
            for value in node.values():
                walk(value, node)
        elif isinstance(node, list):
            for value in node:
                walk(value, owner)
        elif isinstance(node, str) and (fix := Fix.from_text(node)):
            score = owner.get("score") or owner.get("similarity") or 0
            memory_id = owner.get("memory_id") or owner.get("id") or ""
            hit = Hit(fix, round(float(score), 3), str(memory_id))
            if fix.id not in found or found[fix.id].score < hit.score:
                found[fix.id] = hit

    walk(data, {})
    return sorted(found.values(), key=lambda h: -h.score)
