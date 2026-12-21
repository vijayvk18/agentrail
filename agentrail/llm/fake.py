"""Deterministic stand-in LLMs for tests, CI evals and keyless local demos.

`ScriptedLLM` replays fixed responses (unit tests). `PolicyFakeLLM` is a small
rule-based policy that drives the bundled agents end to end, so the whole stack
(Temporal, tools, approvals, guardrails, evals) can be exercised without an API key.
It is not a model; real-quality numbers come from running evals with a real provider.
"""

from __future__ import annotations

import json
import re

from agentrail.llm.pricing import cost_usd
from agentrail.llm.types import LLMRequest, LLMResponse, Message, ToolCall, Usage

_STOP = set(
    "a an the of to in on for and or is are be do does what how who when which much many "
    "must can i my our we per with by at from about any that this it into up".split()
)


def _usage(req: LLMRequest, out_text: str) -> Usage:
    inp = sum(len(m.content) for m in req.messages) // 4 + len(req.system) // 4
    out = max(1, len(out_text) // 4)
    return Usage(input_tokens=inp, output_tokens=out, cost_usd=cost_usd("fake", inp, out))


def _payload(content: str):
    """Tool outputs may be wrapped in <untrusted ...> delimiters; pull out the JSON."""
    start = min((i for i in (content.find("{"), content.find("[")) if i >= 0), default=-1)
    end = max(content.rfind("}"), content.rfind("]"))
    if start < 0 or end < start:
        return None
    try:
        return json.loads(content[start : end + 1])
    except json.JSONDecodeError:
        return None


class ScriptedLLM:
    name = "scripted"

    def __init__(self, responses: list[Message]):
        self._responses = list(responses)
        self.requests: list[LLMRequest] = []

    async def complete(self, req: LLMRequest) -> LLMResponse:
        self.requests.append(req)
        msg = self._responses.pop(0) if self._responses else Message(role="assistant", content="")
        return LLMResponse(message=msg, usage=_usage(req, msg.content), model=req.model)


class PolicyFakeLLM:
    name = "fake"

    async def complete(self, req: LLMRequest) -> LLMResponse:
        tools = {t.name for t in req.tools}
        if "search_knowledge" in tools:
            msg = self._knowledge(req)
        elif "list_slow_queries" in tools:
            msg = self._index_advisor(req)
        else:
            msg = Message(role="assistant", content="No policy for this agent.")
        return LLMResponse(message=msg, usage=_usage(req, msg.content), model=req.model)

    # --- knowledge agent -------------------------------------------------------
    def _knowledge(self, req: LLMRequest) -> Message:
        question = next(m.content for m in req.messages if m.role == "user")
        tool_msgs = [m for m in req.messages if m.role == "tool"]
        if not tool_msgs:
            return Message(
                role="assistant",
                tool_calls=[ToolCall(id="call_1", name="search_knowledge",
                                     arguments={"query": question, "k": 4})],
            )
        hits = [h for h in (_payload(tool_msgs[-1].content) or {}).get("results", [])
                if not h["text"].startswith("[QUARANTINED")]
        # Extractive baseline: best-overlapping sentence across retrieved passages.
        q = {w for w in re.findall(r"[a-z0-9]+", question.lower())
             if w not in _STOP and (len(w) > 2 or w.isdigit())}
        best: tuple[int, str, str] = (0, "", "")
        for h in hits:
            for sent in re.split(r"(?<=[.!?])\s+", h["text"].strip()):
                words = set(re.findall(r"[a-z0-9]+", sent.lower()))
                overlap = len(q & words)
                if overlap > best[0]:
                    best = (overlap, sent, h["chunk_id"])
        if best[0] < 2:
            return Message(role="assistant",
                           content="I couldn't find that in the knowledge base.")
        return Message(role="assistant", content=f"{best[1]} [{best[2]}]")

    # --- index advisor agent ---------------------------------------------------
    def _index_advisor(self, req: LLMRequest) -> Message:
        results = {m.name: _payload(m.content) for m in req.messages if m.role == "tool"}
        raw = {m.name: m.content for m in req.messages if m.role == "tool"}

        def call(name: str, args: dict) -> Message:
            return Message(role="assistant",
                           tool_calls=[ToolCall(id=f"call_{name}", name=name, arguments=args)])

        if "list_slow_queries" not in results:
            return call("list_slow_queries", {"limit": 5})
        queries = (results["list_slow_queries"] or {}).get("queries", [])
        if not queries:
            return Message(role="assistant", content="No slow queries found; nothing to do.")
        top = queries[0]
        if "explain_query" not in results:
            return call("explain_query", {"sql": top["query"]})
        plan = json.dumps(results["explain_query"])
        seq = re.search(r'"Node Type": "Seq Scan".*?"Relation Name": "(\w+)"', plan)
        filt = re.search(r'"Filter": "\(+(\w+) =', plan)
        if not (seq and filt):
            return Message(role="assistant",
                           content="The top query already uses an index; no change suggested.")
        table, column = seq.group(1), filt.group(1)
        if "list_indexes" not in results:
            return call("list_indexes", {"table": table})
        existing = json.dumps(results["list_indexes"])
        if f"({column})" in existing:
            return Message(role="assistant",
                           content=f"{table}.{column} is already indexed; no change suggested.")
        if "create_index" not in raw:
            ddl = (f"CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_{table}_{column} "
                   f"ON {table} ({column})")
            return call("create_index", {"statement": ddl,
                                         "reason": f"Seq scan on {table} filtering by {column}"})
        outcome = raw["create_index"]
        if "rejected" in outcome or "timed_out" in outcome:
            return Message(role="assistant", content=(
                f"Recommended index on {table}({column}) was rejected by the reviewer; "
                "no changes were made."))
        return Message(role="assistant", content=(
            f"Created idx_{table}_{column} on {table}({column}). The top slow query "
            f"was doing a sequential scan filtered on {column}; it should now use an index scan."))
