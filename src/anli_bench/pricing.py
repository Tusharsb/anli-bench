"""Approximate list prices, used only to estimate the cost of a run.

Prices are US dollars per million tokens on the Claude API (first party). They change;
check https://platform.claude.com/docs/en/about-claude/pricing before relying on them.
Message Batches are billed at 50% of these rates.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_write: float  # 5-minute cache write
    cache_read: float


def _std(inp: float, out: float, cache_read: float | None = None) -> Price:
    return Price(inp, out, inp * 1.25, cache_read if cache_read is not None else inp * 0.1)


PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(8.0, 40.0, 10.0, 0.20),
    "claude-fable-5-1": Price(10.0, 50.0, 12.5, 0.25),
    "claude-fable-5": Price(10.0, 50.0, 12.5, 1.0),
    "claude-opus-5-5": _std(4.0, 20.0, 0.20),
    "claude-opus-5": _std(5.0, 25.0, 0.50),
    "claude-opus-4-8": _std(5.0, 25.0),
    "claude-opus-4-7": _std(5.0, 25.0),
    "claude-opus-4-6": _std(5.0, 25.0),
    "claude-sonnet-5-5": _std(2.0, 10.0, 0.10),
    "claude-sonnet-5": _std(2.0, 10.0),
    "claude-sonnet-4-6": _std(3.0, 15.0),
    "claude-haiku-5-5": _std(0.10, 0.50),
    "claude-haiku-4-5": _std(1.0, 5.0),
}

BATCH_DISCOUNT = 0.5


def record_cost(model: str, usage: dict | None, batch: bool = False) -> float | None:
    """Cost of one request in dollars, or None if the model's price is unknown."""
    price = PRICES.get(model)
    if price is None or not usage:
        return None
    cost = (
        usage.get("input_tokens", 0) * price.input
        + usage.get("output_tokens", 0) * price.output
        + usage.get("cache_creation_input_tokens", 0) * price.cache_write
        + usage.get("cache_read_input_tokens", 0) * price.cache_read
    ) / 1_000_000
    return cost * (BATCH_DISCOUNT if batch else 1.0)
