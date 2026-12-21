"""Durable agent run as a Temporal workflow.

Why Temporal for agents:
- A run survives worker crashes and deploys mid-loop; completed LLM calls are not
  re-billed on replay because their results live in workflow history.
- Human approval is a signal plus a durable timer, so a run can wait hours or days
  for a reviewer at zero compute cost.
- Retries/backoff for flaky LLM APIs are declarative (RetryPolicy), not hand-rolled.
- `state` is a query: the API reads live progress without touching a database.
"""

from __future__ import annotations

from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from agentrail.agent.engine import AgentEngine, EnginePorts
    from agentrail.agent.models import (
        ApprovalDecision,
        RunInput,
        RunSnapshot,
        ToolInvocation,
        ToolResult,
    )
    from agentrail.llm.types import LLMRequest, LLMResponse, ToolCall

LLM_RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=2),
    backoff_coefficient=2.0,
    maximum_interval=timedelta(minutes=1),
    maximum_attempts=6,
    non_retryable_error_types=["LLMFatal"],
)
TOOL_RETRY = RetryPolicy(initial_interval=timedelta(seconds=1), maximum_attempts=3)


@workflow.defn(name="AgentRun")
class AgentWorkflow:
    def __init__(self) -> None:
        self._engine: AgentEngine | None = None
        self._decisions: dict[str, ApprovalDecision] = {}

    @workflow.run
    async def run(self, inp: RunInput) -> RunSnapshot:
        self._engine = AgentEngine(
            inp,
            EnginePorts(
                call_llm=self._call_llm,
                call_tool=self._call_tool,
                wait_for_approval=self._wait_for_approval,
            ),
        )
        return await self._engine.run()

    async def _call_llm(self, req: LLMRequest) -> LLMResponse:
        return await workflow.execute_activity(
            "llm_complete", req, result_type=LLMResponse,
            start_to_close_timeout=timedelta(seconds=120), retry_policy=LLM_RETRY,
        )

    async def _call_tool(self, inv: ToolInvocation) -> ToolResult:
        return await workflow.execute_activity(
            "execute_tool", inv, result_type=ToolResult,
            start_to_close_timeout=timedelta(seconds=60), retry_policy=TOOL_RETRY,
        )

    async def _wait_for_approval(self, call: ToolCall, timeout_s: int) -> ApprovalDecision | None:
        try:
            await workflow.wait_condition(lambda: call.id in self._decisions,
                                          timeout=timedelta(seconds=timeout_s))
        except TimeoutError:
            return None
        return self._decisions.pop(call.id)

    @workflow.signal
    def approve(self, decision: ApprovalDecision) -> None:
        pending = self._engine.state.pending_approval if self._engine else None
        if pending and pending.tool_call.id == decision.tool_call_id:
            self._decisions[decision.tool_call_id] = decision

    @workflow.query
    def state(self) -> RunSnapshot | None:
        return self._engine.state if self._engine else None
