"""Tool execution with guardrails, shared by the Temporal activity and the local runtime."""

from __future__ import annotations

import json

from agentrail.agent.models import ToolInvocation, ToolResult
from agentrail.guardrails import injection
from agentrail.guardrails.pii import redact
from agentrail.tools.registry import ToolContext, ToolError, ToolRegistry

QUARANTINED = "[QUARANTINED: passage removed by prompt-injection filter]"


def _quarantine(payload: object, guard: dict) -> object:
    """Scan list items individually so one poisoned document doesn't hide the rest."""
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        for item in payload["results"]:
            text = item.get("text", "") if isinstance(item, dict) else ""
            result = injection.scan(text)
            if result.flagged:
                item["text"] = QUARANTINED
                guard.setdefault("injection_quarantined", []).append(
                    {"chunk_id": item.get("chunk_id"), "score": result.score,
                     "matches": result.matches}
                )
    return payload


async def execute_tool_guarded(
    registry: ToolRegistry, inv: ToolInvocation, ctx: ToolContext
) -> ToolResult:
    name = inv.call.name
    try:
        raw = await registry.execute(name, inv.call.arguments, ctx)
    except ToolError as e:
        return ToolResult(tool_call_id=inv.call.id, name=name, is_error=True,
                          content=json.dumps({"error": str(e)}))

    guard: dict = {}
    red = redact(raw)
    if red.redacted:
        guard["pii_redacted"] = red.counts
    content = red.text

    try:
        content = json.dumps(_quarantine(json.loads(content), guard))
    except json.JSONDecodeError:
        result = injection.scan(content)
        if result.flagged:
            guard["injection_quarantined"] = [{"score": result.score, "matches": result.matches}]
            content = QUARANTINED

    return ToolResult(tool_call_id=inv.call.id, name=name,
                      content=injection.spotlight(name, content), guardrails=guard)
