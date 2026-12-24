import asyncio
import json

import pytest
from aiohttp import web

from fixonce.brains import BrainError, LLMBrain, Provider
from fixonce.world import load_tickets


def reply(name, arguments):
    call = {"id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}}
    return {"choices": [{"message": {"content": None, "tool_calls": [call]}}], "usage": {}}


async def ask(*answers, retry_after="0"):
    """Run one model step against a fake provider that plays (status, body) answers."""
    seen, left = [], list(answers)

    async def handler(request):
        seen.append(await request.json())
        status, body = left.pop(0)
        return web.json_response(body, status=status, headers={"Retry-After": retry_after})

    app = web.Application()
    app.router.add_post("/", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        brain = LLMBrain([Provider("fake", f"http://127.0.0.1:{port}/", "k", "m")])
        await brain.start(load_tickets()[0], [])
        return await brain.next(None), seen
    finally:
        await runner.cleanup()


GOOD = (200, reply("search_docs", json.dumps({"query": "sync"})))
REJECTED = (400, {"error": {"code": "tool_use_failed"}})


@pytest.mark.parametrize("bad", [REJECTED, (200, reply("search_docs", "{broken")), (429, {})])
async def test_a_bad_answer_gets_a_second_try(bad):
    step, seen = await ask(bad, GOOD)
    assert (step.tool, step.args) == ("search_docs", {"query": "sync"})
    assert len(seen) == 2


async def test_two_malformed_answers_are_an_error():
    with pytest.raises(BrainError, match="valid tool call"):
        await ask(REJECTED, REJECTED)


async def test_a_wrong_key_is_reported():
    with pytest.raises(BrainError, match="HTTP 401"):
        await ask((401, {"error": "bad key"}))


async def test_a_used_up_daily_limit_is_reported_at_once():
    with pytest.raises(BrainError, match="HTTP 429"):
        await asyncio.wait_for(ask((429, {}), retry_after="864"), timeout=5)
