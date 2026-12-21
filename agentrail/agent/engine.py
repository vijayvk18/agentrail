"""The agent loop, written once and run in two places.

The engine is pure orchestration: it never does I/O itself. All side effects go
through `EnginePorts`. In the Temporal workflow the ports are activities and a
signal-backed `wait_condition`, which makes every step durable and replayable; in
the local runtime and in evals they are direct async calls. Same logic, same tests.

Because the engine runs inside Temporal workflow code it must be deterministic: no
clocks, randomness, network or threads here.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from agentrail.agent.models import (
    ApprovalDecision,
    PendingApproval,
    RunInput,
    RunSnapshot,
    ToolInvocation,
    ToolResult,
    TraceEvent,
)
from agentrail.guardrails.pii import redact
from agentrail.llm.types import LLMRequest, LLMResponse, Message, ToolCall


@dataclass
class EnginePorts:
    call_llm: Callable[[LLMRequest], Awaitable[LLMResponse]]
    call_tool: Callable[[ToolInvocation], Awaitable[ToolResult]]
    # Returns None on timeout. In Temporal this is a durable timer + signal.
    wait_for_approval: Callable[[ToolCall, int], Awaitable[ApprovalDecision | None]]


class AgentEngine:
    def __init__(self, inp: RunInput, ports: EnginePorts):
        self.inp = inp
        self.ports = ports
        self.risk = {t.name: t.risk for t in inp.tools}
        self.state = RunSnapshot(
            run_id=inp.run_id,
            tenant_id=inp.tenant_id,
            agent=inp.agent,
            messages=[Message(role="user", content=inp.input)],
        )

    def _event(self, type_: str, **detail) -> None:
        self.state.trace.append(TraceEvent(step=self.state.step, type=type_, detail=detail))

    async def run(self) -> RunSnapshot:
        s = self.state
        while True:
            if s.step >= self.inp.max_steps:
                s.status = "max_steps"
                s.error = f"stopped after {self.inp.max_steps} steps without a final answer"
                self._event("limit", reason="max_steps")
                return s
            if s.usage.cost_usd >= self.inp.run_budget_usd:
                s.status = "budget_exceeded"
                s.error = (f"run budget ${self.inp.run_budget_usd:.2f} reached "
                           f"(spent ${s.usage.cost_usd:.4f})")
                self._event("limit", reason="run_budget", spent=s.usage.cost_usd)
                return s

            s.step += 1
            resp = await self.ports.call_llm(
                LLMRequest(
                    tenant_id=self.inp.tenant_id,
                    model=self.inp.model,
                    system=self.inp.system_prompt,
                    messages=s.messages,
                    tools=self.inp.tools,
                    max_tokens=self.inp.max_tokens,
                )
            )
            s.usage = s.usage + resp.usage
            s.messages.append(resp.message)
            self._event("llm", model=resp.model, stop_reason=resp.stop_reason,
                        tool_calls=[c.name for c in resp.message.tool_calls],
                        input_tokens=resp.usage.input_tokens,
                        output_tokens=resp.usage.output_tokens, cost_usd=resp.usage.cost_usd)

            if not resp.message.tool_calls:
                cleaned = redact(resp.message.content)
                if cleaned.redacted:
                    self._event("guardrail", kind="pii_redacted_output", counts=cleaned.counts)
                s.output = cleaned.text
                s.status = "completed"
                return s

            reads = [c for c in resp.message.tool_calls if self.risk.get(c.name) != "write"]
            writes = [c for c in resp.message.tool_calls if self.risk.get(c.name) == "write"]

            # Read-only tools fan out in parallel (Temporal runs them as concurrent activities).
            results = await asyncio.gather(*(self._run_tool(c) for c in reads))
            for c in writes:  # writes are serialised, each behind its own approval
                results.append(await self._approve_then_run(c))

            order = {c.id: i for i, c in enumerate(resp.message.tool_calls)}
            for r in sorted(results, key=lambda r: order[r.tool_call_id]):
                s.messages.append(Message(role="tool", tool_call_id=r.tool_call_id, name=r.name,
                                          content=r.content))

    async def _run_tool(self, call: ToolCall) -> ToolResult:
        result = await self.ports.call_tool(
            ToolInvocation(tenant_id=self.inp.tenant_id, run_id=self.inp.run_id, call=call)
        )
        self._event("tool", name=call.name, arguments=call.arguments, is_error=result.is_error)
        if result.guardrails:
            self._event("guardrail", tool=call.name, **result.guardrails)
        return result

    async def _approve_then_run(self, call: ToolCall) -> ToolResult:
        s = self.state
        s.status = "awaiting_approval"
        s.pending_approval = PendingApproval(tool_call=call, step=s.step)
        self._event("approval", phase="requested", tool=call.name, arguments=call.arguments)

        decision = await self.ports.wait_for_approval(call, self.inp.approval_timeout_seconds)

        s.pending_approval = None
        s.status = "running"
        if decision is None or not decision.approved:
            outcome = "timed_out" if decision is None else "rejected"
            self._event("approval", phase=outcome, tool=call.name,
                        reviewer=decision.reviewer if decision else None,
                        note=decision.note if decision else None)
            return ToolResult(
                tool_call_id=call.id, name=call.name, is_error=True,
                content=json.dumps({"status": "rejected" if decision else "approval_timed_out",
                                    "note": decision.note if decision else None,
                                    "message": "Not executed. Do not retry the same action."}),
            )
        self._event("approval", phase="approved", tool=call.name, reviewer=decision.reviewer)
        return await self._run_tool(call)
