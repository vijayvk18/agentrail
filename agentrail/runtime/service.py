"""Run service: how the API starts, inspects and approves agent runs.

`TemporalRunService` is the production path. `LocalRunService` runs the same engine
in-process (asyncio tasks) so the API can be demoed and tested without a Temporal
cluster; it is not durable.
"""

from __future__ import annotations

import asyncio
from typing import Protocol

from agentrail.agent.engine import AgentEngine, EnginePorts
from agentrail.agent.models import ApprovalDecision, RunInput, RunSnapshot, ToolInvocation
from agentrail.agent.tool_exec import execute_tool_guarded
from agentrail.llm.types import LLMRequest, ToolCall
from agentrail.runtime.wiring import Deps
from agentrail.tools.registry import ToolContext


class RunNotFound(Exception):
    pass


class RunService(Protocol):
    async def start(self, inp: RunInput) -> None: ...
    async def get(self, run_id: str) -> RunSnapshot: ...
    async def approve(self, run_id: str, decision: ApprovalDecision) -> None: ...


class TemporalRunService:
    def __init__(self, client, task_queue: str):
        self.client, self.task_queue = client, task_queue

    async def start(self, inp: RunInput) -> None:
        await self.client.start_workflow(
            "AgentRun", inp, id=inp.run_id, task_queue=self.task_queue
        )

    async def get(self, run_id: str) -> RunSnapshot:
        from temporalio.service import RPCError

        handle = self.client.get_workflow_handle(run_id, result_type=RunSnapshot)
        try:
            desc = await handle.describe()
        except RPCError as e:
            raise RunNotFound(run_id) from e
        if desc.status and desc.status.name == "COMPLETED":
            return await handle.result()
        snap = await handle.query("state", result_type=RunSnapshot)
        if snap is None:
            raise RunNotFound(run_id)
        return snap

    async def approve(self, run_id: str, decision: ApprovalDecision) -> None:
        await self.client.get_workflow_handle(run_id).signal("approve", decision)


class LocalRunService:
    def __init__(self, deps: Deps):
        self.deps = deps
        self._engines: dict[str, AgentEngine] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._decisions: dict[str, asyncio.Future] = {}

    async def start(self, inp: RunInput) -> None:
        deps = self.deps

        async def call_llm(req: LLMRequest):
            resp = await deps.llm.complete(req)
            await deps.limits.add_spend(req.tenant_id, resp.usage.cost_usd)
            return resp

        async def call_tool(inv: ToolInvocation):
            ctx = ToolContext(tenant_id=inv.tenant_id, run_id=inv.run_id,
                              knowledge=deps.knowledge, database=deps.database)
            return await execute_tool_guarded(deps.registry, inv, ctx)

        async def wait_for_approval(call: ToolCall, timeout_s: int):
            fut = asyncio.get_running_loop().create_future()
            self._decisions[f"{inp.run_id}:{call.id}"] = fut
            try:
                return await asyncio.wait_for(fut, timeout_s)
            except TimeoutError:
                return None
            finally:
                self._decisions.pop(f"{inp.run_id}:{call.id}", None)

        engine = AgentEngine(inp, EnginePorts(call_llm, call_tool, wait_for_approval))
        self._engines[inp.run_id] = engine
        self._tasks[inp.run_id] = asyncio.create_task(self._guard(engine))

    @staticmethod
    async def _guard(engine: AgentEngine) -> None:
        try:
            await engine.run()
        except Exception as e:  # surface crashes on the snapshot instead of losing them
            engine.state.status = "failed"
            engine.state.error = f"{type(e).__name__}: {e}"

    async def get(self, run_id: str) -> RunSnapshot:
        if run_id not in self._engines:
            raise RunNotFound(run_id)
        return self._engines[run_id].state

    async def approve(self, run_id: str, decision: ApprovalDecision) -> None:
        fut = self._decisions.get(f"{run_id}:{decision.tool_call_id}")
        if fut and not fut.done():
            fut.set_result(decision)

    async def wait(self, run_id: str, timeout: float = 5.0) -> RunSnapshot:
        """Test helper: wait until the run finishes or parks on an approval."""
        async def _poll():
            while True:
                s = self._engines[run_id].state
                if s.status != "running":
                    return s
                await asyncio.sleep(0.01)

        return await asyncio.wait_for(_poll(), timeout)
