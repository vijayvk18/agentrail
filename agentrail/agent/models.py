from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from agentrail.llm.types import Message, ToolCall, ToolSpec, Usage

RunStatus = Literal[
    "running", "awaiting_approval", "completed", "failed", "budget_exceeded", "max_steps"
]


class RunInput(BaseModel):
    run_id: str
    tenant_id: str
    agent: str
    input: str
    system_prompt: str
    model: str
    tools: list[ToolSpec]
    max_steps: int = 8
    max_tokens: int = 1024
    run_budget_usd: float = 0.5
    approval_timeout_seconds: int = 86_400


class ApprovalDecision(BaseModel):
    tool_call_id: str
    approved: bool
    reviewer: str | None = None
    note: str | None = None


class PendingApproval(BaseModel):
    tool_call: ToolCall
    step: int


class ToolInvocation(BaseModel):
    tenant_id: str
    run_id: str
    call: ToolCall


class ToolResult(BaseModel):
    tool_call_id: str
    name: str
    content: str
    is_error: bool = False
    guardrails: dict[str, Any] = Field(default_factory=dict)


class TraceEvent(BaseModel):
    step: int
    type: Literal["llm", "tool", "approval", "guardrail", "limit"]
    detail: dict[str, Any] = Field(default_factory=dict)


class RunSnapshot(BaseModel):
    run_id: str
    tenant_id: str
    agent: str
    status: RunStatus = "running"
    step: int = 0
    messages: list[Message] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    pending_approval: PendingApproval | None = None
    trace: list[TraceEvent] = Field(default_factory=list)
    output: str | None = None
    error: str | None = None
