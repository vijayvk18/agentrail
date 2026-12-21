"""Provider-neutral message and tool-calling types.

Everything here is a Pydantic model so it serialises cleanly through Temporal's
pydantic data converter (workflow inputs, activity args, query results).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant", "tool"]


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None  # set when role == "tool"
    name: str | None = None  # tool name when role == "tool"


class ToolSpec(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]
    risk: Literal["read", "write"] = "read"


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=round(self.cost_usd + other.cost_usd, 6),
        )


class LLMRequest(BaseModel):
    tenant_id: str
    model: str
    system: str
    messages: list[Message]
    tools: list[ToolSpec] = Field(default_factory=list)
    max_tokens: int = 1024
    temperature: float = 0.0


class LLMResponse(BaseModel):
    message: Message
    usage: Usage = Field(default_factory=Usage)
    model: str
    stop_reason: str = "end_turn"
