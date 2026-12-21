"""Typed tool registry.

Tools are plain async functions with a Pydantic args model. The registry derives the
JSON schema the model sees, validates arguments the model sends back (bad args become
a tool error the model can correct, not a crash) and carries a risk level: `write`
tools pause the durable workflow for human approval before they execute.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from agentrail.llm.types import ToolSpec


class ToolContext(BaseModel):
    """What a tool may touch. Built per call by the worker; always tenant-scoped."""

    model_config = {"arbitrary_types_allowed": True}

    tenant_id: str
    run_id: str
    knowledge: Any = None  # KnowledgeStore
    database: Any = None  # DatabaseInspector


class ToolError(Exception):
    """An error the model should see and can recover from (bad args, unsafe SQL...)."""


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[ToolContext, Any], Awaitable[Any]]
    risk: Literal["read", "write"] = "read"

    def spec(self) -> ToolSpec:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return ToolSpec(name=self.name, description=self.description, input_schema=schema,
                        risk=self.risk)


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def tool(self, name: str, description: str, args: type[BaseModel],
             risk: Literal["read", "write"] = "read"):
        def deco(fn):
            self.tools[name] = Tool(name, description, args, fn, risk)
            return fn

        return deco

    def specs(self, names: list[str]) -> list[ToolSpec]:
        return [self.tools[n].spec() for n in names]

    async def execute(self, name: str, arguments: dict[str, Any], ctx: ToolContext) -> str:
        tool = self.tools.get(name)
        if tool is None:
            raise ToolError(f"unknown tool: {name}")
        try:
            args = tool.args_model.model_validate(arguments)
        except ValidationError as e:
            raise ToolError(f"invalid arguments for {name}: {e.errors(include_url=False)}") from e
        result = await tool.fn(ctx, args)
        return result if isinstance(result, str) else json.dumps(result, default=str)
