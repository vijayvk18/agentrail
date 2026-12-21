"""Temporal activities: the only place the durable agent touches the outside world."""

from __future__ import annotations

from temporalio import activity
from temporalio.exceptions import ApplicationError

from agentrail.agent.models import ToolInvocation, ToolResult
from agentrail.agent.tool_exec import execute_tool_guarded
from agentrail.guardrails.limits import Limits
from agentrail.llm.providers import LLMProvider, RetryableLLMError
from agentrail.llm.types import LLMRequest, LLMResponse
from agentrail.tools.registry import ToolContext, ToolRegistry


class AgentActivities:
    def __init__(self, llm: LLMProvider, registry: ToolRegistry, knowledge, database,
                 limits: Limits):
        self.llm, self.registry = llm, registry
        self.knowledge, self.database, self.limits = knowledge, database, limits

    @activity.defn(name="llm_complete")
    async def llm_complete(self, req: LLMRequest) -> LLMResponse:
        try:
            resp = await self.llm.complete(req)
        except RetryableLLMError:
            raise  # Temporal retries with backoff per the workflow's RetryPolicy
        except Exception as e:  # auth errors, bad requests: retrying won't help
            raise ApplicationError(str(e), type="LLMFatal", non_retryable=True) from e
        await self.limits.add_spend(req.tenant_id, resp.usage.cost_usd)
        return resp

    @activity.defn(name="execute_tool")
    async def execute_tool(self, inv: ToolInvocation) -> ToolResult:
        ctx = ToolContext(tenant_id=inv.tenant_id, run_id=inv.run_id,
                          knowledge=self.knowledge, database=self.database)
        return await execute_tool_guarded(self.registry, inv, ctx)
