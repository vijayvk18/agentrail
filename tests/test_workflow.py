"""Runs the real Temporal workflow against Temporal's time-skipping test server.

The test server binary is downloaded on first use; if that isn't possible (offline
sandbox) these tests skip. CI runs them.
"""

import uuid
from datetime import timedelta

import pytest
from conftest import make_input
from temporalio.client import Client, WorkflowHandle
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.testing import WorkflowEnvironment

from agentrail.agent.models import ApprovalDecision, RunSnapshot
from agentrail.workflows.worker import build_worker


@pytest.fixture
async def env():
    try:
        e = await WorkflowEnvironment.start_time_skipping(data_converter=pydantic_data_converter)
    except Exception as exc:  # pragma: no cover - depends on network
        pytest.skip(f"Temporal test server unavailable: {exc}")
    yield e
    await e.shutdown()


async def _wait_status(handle: WorkflowHandle, status: str, env) -> RunSnapshot:
    for _ in range(100):
        snap = await handle.query("state", result_type=RunSnapshot)
        if snap and snap.status == status:
            return snap
        await env.sleep(timedelta(milliseconds=50))
    raise AssertionError(f"never reached {status}")


async def test_durable_run_waits_for_signal(env, deps):
    client: Client = env.client
    q = f"tq-{uuid.uuid4()}"
    async with build_worker(client, q, deps):
        inp = make_input(run_id=f"run_acme_{uuid.uuid4().hex[:8]}")
        handle = await client.start_workflow("AgentRun", inp, id=inp.run_id, task_queue=q,
                                            result_type=RunSnapshot)
        snap = await _wait_status(handle, "awaiting_approval", env)
        call = snap.pending_approval.tool_call
        await handle.signal("approve", ApprovalDecision(tool_call_id=call.id, approved=True,
                                                        reviewer="dba"))
        result = await handle.result()
    assert result.status == "completed"
    assert deps.database.created


async def test_approval_times_out_on_durable_timer(env, deps):
    client: Client = env.client
    q = f"tq-{uuid.uuid4()}"
    async with build_worker(client, q, deps):
        # 1 day timeout; time-skipping makes it instant
        inp = make_input(run_id=f"run_acme_{uuid.uuid4().hex[:8]}",
                         approval_timeout_seconds=86_400)
        handle = await client.start_workflow("AgentRun", inp, id=inp.run_id, task_queue=q,
                                            result_type=RunSnapshot)
        result = await handle.result()
    assert result.status == "completed" and not deps.database.created
    assert any(e.detail.get("phase") == "timed_out" for e in result.trace)
