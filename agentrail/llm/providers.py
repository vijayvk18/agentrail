"""LLM provider adapters behind one interface.

Each adapter translates the neutral `LLMRequest` into the vendor wire format and
back, so the agent loop, workflows and evals never touch vendor SDK types.
"""

from __future__ import annotations

import json
from typing import Protocol

from agentrail.llm.pricing import cost_usd
from agentrail.llm.types import LLMRequest, LLMResponse, Message, ToolCall, Usage


class RetryableLLMError(Exception):
    """Rate limits, overloads, timeouts: safe to retry or fail over to another model."""


class LLMProvider(Protocol):
    name: str

    async def complete(self, req: LLMRequest) -> LLMResponse: ...


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str | None = None):
        import anthropic

        self._anthropic = anthropic
        self._client = anthropic.AsyncAnthropic(api_key=api_key)

    @staticmethod
    def to_wire(messages: list[Message]) -> list[dict]:
        wire: list[dict] = []
        for m in messages:
            if m.role == "tool":
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
                # Anthropic wants all tool results for a turn in a single user message.
                if wire and wire[-1]["role"] == "user" and isinstance(wire[-1]["content"], list):
                    wire[-1]["content"].append(block)
                else:
                    wire.append({"role": "user", "content": [block]})
            elif m.role == "assistant":
                blocks: list[dict] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for tc in m.tool_calls:
                    blocks.append(
                        {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                    )
                wire.append({"role": "assistant", "content": blocks})
            elif m.role == "user":
                wire.append({"role": "user", "content": m.content})
        return wire

    async def complete(self, req: LLMRequest) -> LLMResponse:
        try:
            resp = await self._client.messages.create(
                model=req.model,
                system=req.system,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                messages=self.to_wire(req.messages),
                tools=[
                    {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                    for t in req.tools
                ],
            )
        except (self._anthropic.RateLimitError, self._anthropic.APITimeoutError,
                self._anthropic.InternalServerError, self._anthropic.APIConnectionError) as e:
            raise RetryableLLMError(str(e)) from e

        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [
            ToolCall(id=b.id, name=b.name, arguments=dict(b.input))
            for b in resp.content
            if b.type == "tool_use"
        ]
        u = resp.usage
        return LLMResponse(
            message=Message(role="assistant", content=text, tool_calls=calls),
            usage=Usage(
                input_tokens=u.input_tokens,
                output_tokens=u.output_tokens,
                cost_usd=cost_usd(req.model, u.input_tokens, u.output_tokens),
            ),
            model=req.model,
            stop_reason=resp.stop_reason or "end_turn",
        )


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str | None = None):
        import openai

        self._openai = openai
        self._client = openai.AsyncOpenAI(api_key=api_key)

    @staticmethod
    def to_wire(system: str, messages: list[Message]) -> list[dict]:
        wire: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            if m.role == "tool":
                wire.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
            elif m.role == "assistant":
                item: dict = {"role": "assistant", "content": m.content or None}
                if m.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                        }
                        for tc in m.tool_calls
                    ]
                wire.append(item)
            elif m.role == "user":
                wire.append({"role": "user", "content": m.content})
        return wire

    async def complete(self, req: LLMRequest) -> LLMResponse:
        kwargs: dict = {}
        if req.tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    },
                }
                for t in req.tools
            ]
        try:
            resp = await self._client.chat.completions.create(
                model=req.model,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                messages=self.to_wire(req.system, req.messages),
                **kwargs,
            )
        except (self._openai.RateLimitError, self._openai.APITimeoutError,
                self._openai.InternalServerError, self._openai.APIConnectionError) as e:
            raise RetryableLLMError(str(e)) from e

        choice = resp.choices[0]
        calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=json.loads(tc.function.arguments or "{}"),
            )
            for tc in (choice.message.tool_calls or [])
        ]
        u = resp.usage
        inp, out = (u.prompt_tokens, u.completion_tokens) if u else (0, 0)
        return LLMResponse(
            message=Message(role="assistant", content=choice.message.content or "",
                            tool_calls=calls),
            usage=Usage(input_tokens=inp, output_tokens=out,
                        cost_usd=cost_usd(req.model, inp, out)),
            model=req.model,
            stop_reason=choice.finish_reason or "stop",
        )


class FallbackRouter:
    """Try the primary model, fail over to the next on retryable errors.

    Temporal retries the whole activity on top of this, so a full outage turns into
    backoff + retry instead of a failed agent run.
    """

    name = "router"

    def __init__(self, provider: LLMProvider, fallback_models: list[str]):
        self.provider = provider
        self.fallback_models = fallback_models

    async def complete(self, req: LLMRequest) -> LLMResponse:
        models = [req.model, *[m for m in self.fallback_models if m != req.model]]
        last: Exception | None = None
        for model in models:
            try:
                return await self.provider.complete(req.model_copy(update={"model": model}))
            except RetryableLLMError as e:
                last = e
        assert last is not None
        raise last


def build_provider(name: str, fallback_models: list[str] | None = None) -> LLMProvider:
    if name == "anthropic":
        base: LLMProvider = AnthropicProvider()
    elif name == "openai":
        base = OpenAIProvider()
    elif name == "fake":
        from agentrail.llm.fake import PolicyFakeLLM

        base = PolicyFakeLLM()
    else:
        raise ValueError(f"unknown provider {name}")
    return FallbackRouter(base, fallback_models or [])
