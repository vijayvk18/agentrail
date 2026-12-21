import pytest

from agentrail.llm.fake import ScriptedLLM
from agentrail.llm.pricing import cost_usd
from agentrail.llm.providers import (
    AnthropicProvider,
    FallbackRouter,
    OpenAIProvider,
    RetryableLLMError,
)
from agentrail.llm.types import LLMRequest, Message, ToolCall

CONVO = [
    Message(role="user", content="hi"),
    Message(role="assistant", content="checking", tool_calls=[
        ToolCall(id="t1", name="a", arguments={"x": 1}),
        ToolCall(id="t2", name="b", arguments={}),
    ]),
    Message(role="tool", tool_call_id="t1", name="a", content="r1"),
    Message(role="tool", tool_call_id="t2", name="b", content="r2"),
]


def test_anthropic_wire_groups_tool_results():
    wire = AnthropicProvider.to_wire(CONVO)
    assert [m["role"] for m in wire] == ["user", "assistant", "user"]
    assert [b["type"] for b in wire[1]["content"]] == ["text", "tool_use", "tool_use"]
    assert [b["tool_use_id"] for b in wire[2]["content"]] == ["t1", "t2"]


def test_openai_wire_format():
    wire = OpenAIProvider.to_wire("sys", CONVO)
    assert wire[0] == {"role": "system", "content": "sys"}
    assert wire[2]["tool_calls"][0]["function"] == {"name": "a", "arguments": '{"x": 1}'}
    assert [m["role"] for m in wire[3:]] == ["tool", "tool"]


def test_cost_table_and_unknown_model_fails_closed():
    assert cost_usd("claude-sonnet-5-5", 1_000_000, 0) == 3.0
    assert cost_usd("some-new-model", 1_000_000, 0) == 15.0


class Flaky:
    name = "flaky"

    def __init__(self, bad_models):
        self.bad, self.seen = set(bad_models), []
        self.ok = ScriptedLLM([Message(role="assistant", content="ok")])

    async def complete(self, req):
        self.seen.append(req.model)
        if req.model in self.bad:
            raise RetryableLLMError("overloaded")
        return await self.ok.complete(req)


def _req():
    return LLMRequest(tenant_id="t", model="primary", system="s",
                      messages=[Message(role="user", content="x")])


async def test_router_fails_over():
    p = Flaky({"primary"})
    resp = await FallbackRouter(p, ["backup"]).complete(_req())
    assert resp.message.content == "ok" and p.seen == ["primary", "backup"]


async def test_router_raises_when_all_fail():
    with pytest.raises(RetryableLLMError):
        await FallbackRouter(Flaky({"primary", "backup"}), ["backup"]).complete(_req())
