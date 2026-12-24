"""Browser dashboard: one page and a small JSON API."""

import asyncio
from pathlib import Path

from aiohttp import web

from .brains import make_brain
from .desk import Desk
from .memory import Memory, MemoryFailure
from .world import ACTIONS, ISSUES, load_tickets

STATIC = Path(__file__).parent / "static"
DESK = web.AppKey("desk", Desk)
MODEL = web.AppKey("model", str)
# a specialist knows the runbooks that the agents have to learn
RUNBOOKS = sorted({i.action for i in ISSUES.values() if i.action.startswith("runbook:")})


@web.middleware
async def guard(request: web.Request, handler):
    # a form on another site cannot send JSON, so this also stops cross-site posts
    if request.method == "POST" and request.content_type != "application/json":
        return web.json_response({"error": "Send JSON."}, status=415)
    try:
        return await handler(request)
    except KeyError:
        return web.json_response({"error": "No such ticket or fix."}, status=404)
    except ValueError as e:
        return web.json_response({"error": str(e)}, status=409)
    except MemoryFailure as e:
        return web.json_response({"error": f"Memory is unavailable: {e}"}, status=502)


async def index(_: web.Request) -> web.FileResponse:
    return web.FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


async def state(request: web.Request) -> web.Response:
    desk = request.app[DESK]
    return web.json_response(
        {
            "model": request.app[MODEL],
            "memory": desk.memory.name,
            "runs": [r.public() for r in desk.runs.values()],
            "drafts": [{**vars(d.fix), "ticket_id": d.ticket_id} for d in desk.drafts.values()],
            "approved": desk.approved,
            "actions": ACTIONS | {r: "Runbook known to specialists" for r in RUNBOOKS},
        }
    )


async def solve(request: web.Request) -> web.Response:
    run = await request.app[DESK].solve(request.match_info["id"])
    return web.json_response(run.public())


async def approve(request: web.Request) -> web.Response:
    await request.app[DESK].approve(request.match_info["id"], await _person(request))
    return web.json_response({"ok": True})


async def reject(request: web.Request) -> web.Response:
    request.app[DESK].reject(request.match_info["id"], await _person(request))
    return web.json_response({"ok": True})


async def human_fix(request: web.Request) -> web.Response:
    body = await _body(request)
    action, note = str(body.get("action", "")).strip(), str(body.get("note", "")).strip()
    if not action or not note:
        raise ValueError("Choose a repair and write what was wrong.")
    person = await _person(request)
    solved = await request.app[DESK].human_fix(request.match_info["id"], action, note, person)
    return web.json_response({"solved": solved})


async def _body(request: web.Request) -> dict:
    body = await request.json()  # a bad body raises ValueError
    if not isinstance(body, dict):
        raise ValueError("Send a JSON object.")
    return body


async def _person(request: web.Request) -> str:
    return " ".join(str((await _body(request)).get("person", "")).split())[:40] or "specialist"


def make_app(memory: Memory, offline: bool = False) -> web.Application:
    app = web.Application(middlewares=[guard])
    app[DESK] = Desk(memory, load_tickets(), lambda: make_brain(offline))
    app[MODEL] = make_brain(offline).model
    app.add_routes(
        [
            web.get("/", index),
            web.get("/api/state", state),
            web.post("/api/tickets/{id}/solve", solve),
            web.post("/api/tickets/{id}/human-fix", human_fix),
            web.post("/api/fixes/{id}/approve", approve),
            web.post("/api/fixes/{id}/reject", reject),
        ]
    )
    return app


async def serve(memory: Memory, offline: bool, host: str, port: int) -> None:
    app = make_app(memory, offline)
    try:
        await app[DESK].load_shared()
    except MemoryFailure as e:
        print(f"Known fixes are not listed: {e}")
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    print(f"FixOnce is on http://{host}:{port} (memory: {memory.name}, model: {app[MODEL]})")
    try:
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()
