import time

import pytest
from fastapi.testclient import TestClient

from agentrail.api.main import create_app
from agentrail.config import Settings

ACME = {"X-API-Key": "dev-acme-key"}
GLOBEX = {"X-API-Key": "dev-globex-key"}


@pytest.fixture
def client(deps):
    settings = Settings(runtime="local", llm_provider="fake", llm_model="fake")
    with TestClient(create_app(settings, deps=deps)) as c:
        yield c


def poll(client, run_id, headers=ACME, until=("completed", "awaiting_approval", "failed")):
    for _ in range(200):
        snap = client.get(f"/v1/runs/{run_id}", headers=headers).json()
        if snap["status"] in until:
            return snap
        time.sleep(0.02)
    raise AssertionError(snap)


def test_auth_required(client):
    assert client.get("/v1/agents").status_code == 422
    assert client.get("/v1/agents", headers={"X-API-Key": "nope"}).status_code == 401
    assert {a["name"] for a in client.get("/v1/agents", headers=ACME).json()} == {
        "knowledge", "index_advisor"}


def test_knowledge_run_end_to_end(client):
    r = client.post("/v1/documents", headers=ACME, json={
        "doc_id": "policy", "text": "## Leave\nEmployees get 24 days of paid leave per year."})
    assert r.status_code == 201 and r.json()["chunks"] == 1
    run = client.post("/v1/runs", headers=ACME,
                      json={"agent": "knowledge", "input": "How many days of paid leave?"})
    assert run.status_code == 202
    snap = poll(client, run.json()["run_id"])
    assert snap["status"] == "completed" and "24 days" in snap["output"]
    assert "[policy#0-" in snap["output"]
    assert client.get("/v1/usage", headers=ACME).json()["month_spend_usd"] > 0


def test_approval_flow_and_tenant_isolation(client, deps):
    run_id = client.post("/v1/runs", headers=ACME,
                         json={"agent": "index_advisor", "input": "fix slow queries"}
                         ).json()["run_id"]
    snap = poll(client, run_id)
    assert snap["status"] == "awaiting_approval"
    call_id = snap["pending_approval"]["tool_call"]["id"]

    # another tenant can neither read nor approve it
    assert client.get(f"/v1/runs/{run_id}", headers=GLOBEX).status_code == 404
    assert client.post(f"/v1/runs/{run_id}/approvals", headers=GLOBEX,
                       json={"tool_call_id": call_id, "approved": True}).status_code == 404
    # wrong tool call id
    assert client.post(f"/v1/runs/{run_id}/approvals", headers=ACME,
                       json={"tool_call_id": "bogus", "approved": True}).status_code == 409

    r = client.post(f"/v1/runs/{run_id}/approvals", headers={**ACME, "X-Reviewer": "priya"},
                    json={"tool_call_id": call_id, "approved": True})
    assert r.status_code == 202
    snap = poll(client, run_id, until=("completed", "failed"))
    assert snap["status"] == "completed" and deps.database.created
    approved = [e for e in snap["trace"] if e["detail"].get("phase") == "approved"]
    assert approved[0]["detail"]["reviewer"] == "priya"


def test_rate_limit_and_disabled_agent(deps):
    settings = Settings(runtime="local", llm_provider="fake", AGENTRAIL_TENANTS=(
        '[{"tenant_id":"tiny","api_key":"k","requests_per_minute":1,'
        '"allowed_agents":["knowledge"]}]'))
    with TestClient(create_app(settings, deps=deps)) as c:
        h = {"X-API-Key": "k"}
        assert c.post("/v1/runs", headers=h,
                      json={"agent": "index_advisor", "input": "x"}).status_code == 403
        assert c.post("/v1/runs", headers=h, json={"agent": "knowledge", "input": "x"}
                      ).status_code == 202
        assert c.post("/v1/runs", headers=h, json={"agent": "knowledge", "input": "x"}
                      ).status_code == 429
