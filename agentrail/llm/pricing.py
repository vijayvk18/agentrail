"""USD per 1M tokens (input, output). Kept in one table so cost tracking is auditable.

Prices change; treat these as configuration, not truth. Unknown models fall back
to a conservative default so budgets still fail closed.
"""

from __future__ import annotations

PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (15.0, 75.0),
    "claude-sonnet-5-5": (3.0, 15.0),
    "claude-haiku-5-5": (1.0, 5.0),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4.1-mini": (0.4, 1.6),
    "fake": (1.0, 2.0),
}
DEFAULT_PRICE = (15.0, 75.0)


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    inp, out = PRICES_PER_MTOK.get(model, DEFAULT_PRICE)
    return round((input_tokens * inp + output_tokens * out) / 1_000_000, 6)
