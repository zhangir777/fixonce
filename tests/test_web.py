import pytest
from aiohttp.test_utils import TestClient, TestServer

from fixonce.memory import LocalMemory
from fixonce.web import make_app


@pytest.fixture
async def client():
    async with TestClient(TestServer(make_app(LocalMemory(), offline=True))) as c:
        yield c


async def test_page_and_state(client):
    assert "FixOnce" in await (await client.get("/")).text()
    state = await (await client.get("/api/state")).json()
    assert len(state["runs"]) == 34
    assert "issue" not in state["runs"][0]["ticket"]


async def test_solve_then_approve(client):
    run = await (await client.post("/api/tickets/T-001/solve", json={})).json()
    assert run["status"] == "resolved"
    draft = (await (await client.get("/api/state")).json())["drafts"][0]
    r = await client.post(f"/api/fixes/{draft['id']}/approve", json={"person": "Dana"})
    assert r.status == 200
    state = await (await client.get("/api/state")).json()
    assert (state["drafts"], state["approved"][0]["approved_by"]) == ([], "Dana")


async def test_errors(client):
    assert (await client.post("/api/tickets/T-001/solve", data={"a": 1})).status == 415
    assert (await client.post("/api/tickets/T-999/solve", json={})).status == 404
    assert (await client.post("/api/fixes/fx-0/approve", json={})).status == 404
    body = {"action": "", "note": ""}
    assert (await client.post("/api/tickets/T-001/human-fix", json=body)).status == 409
    await client.post("/api/tickets/T-001/solve", json={})
    assert (await client.post("/api/tickets/T-001/solve", json={})).status == 409
