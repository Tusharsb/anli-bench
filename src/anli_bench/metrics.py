"""Scoring: accuracy with confidence intervals, per-class scores, confusion, cost.

Conventions:

- A refusal, a truncated answer or an unparseable answer counts as wrong. These are the
  model's own outputs.
- An API error (rate limit after retries, server error) is not a model output. It is left
  out of accuracy and reported, and the run is marked incomplete until it is retried.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Iterable

from .data import EXPECTED_SIZES, LABELS, ROUNDS
from .pricing import record_cost

ROUND_NAMES = {"r1": "A1", "r2": "A2", "r3": "A3"}
_Z95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = _Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def _block(ok: list[dict], errors: list[dict], expected: int | None) -> dict:
    n = len(ok)
    correct = sum(1 for r in ok if r.get("correct"))
    lo, hi = wilson_ci(correct, n)
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else None,
        "ci95": [lo, hi] if n else None,
        "refusals": sum(1 for r in ok if r.get("stop_reason") == "refusal"),
        "truncated": sum(1 for r in ok if r.get("stop_reason") == "max_tokens"),
        "unparsed": sum(
            1 for r in ok if r.get("pred") is None and r.get("stop_reason") != "refusal"
        ),
        "fell_back": sum(1 for r in ok if r.get("fell_back")),
        "api_errors": len(errors),
        "expected": expected,
        "complete": expected is not None and n == expected and not errors,
    }


def per_class(ok: list[dict]) -> dict[str, dict]:
    out = {}
    for lab in LABELS:
        tp = sum(1 for r in ok if r["gold"] == lab and r.get("pred") == lab)
        pred_n = sum(1 for r in ok if r.get("pred") == lab)
        gold_n = sum(1 for r in ok if r["gold"] == lab)
        p = tp / pred_n if pred_n else 0.0
        rcl = tp / gold_n if gold_n else 0.0
        f1 = 2 * p * rcl / (p + rcl) if p + rcl else 0.0
        out[lab] = {"precision": p, "recall": rcl, "f1": f1, "support": gold_n}
    return out


def confusion(ok: list[dict]) -> dict[str, dict[str, int]]:
    """Rows are gold labels, columns are predictions (``none`` = no usable label)."""
    cols = (*LABELS, "none")
    counts = Counter((r["gold"], r.get("pred") or "none") for r in ok)
    return {g: {p: counts.get((g, p), 0) for p in cols} for g in LABELS}


def summarize(records: dict[str, dict] | Iterable[dict], config: dict | None = None) -> dict:
    recs = list(records.values()) if isinstance(records, dict) else list(records)
    split = (config or {}).get("split") or (recs[0]["split"] if recs else None)
    ok = [r for r in recs if not r.get("error")]
    errors = [r for r in recs if r.get("error")]

    present = [r for r in ROUNDS if any(x["round"] == r for x in recs)]
    rounds = {}
    for r in present:
        rounds[r] = _block(
            [x for x in ok if x["round"] == r],
            [x for x in errors if x["round"] == r],
            EXPECTED_SIZES.get((r, split)),
        )
    expected_all = (
        sum(EXPECTED_SIZES.get((r, split), 0) for r in present)
        if all((r, split) in EXPECTED_SIZES for r in present)
        else None
    )
    overall = _block(ok, errors, expected_all)
    overall["rounds"] = present

    genres = {}
    r3_ok = [x for x in ok if x["round"] == "r3"]
    for g in sorted({x.get("genre") for x in r3_ok if x.get("genre")}):
        genres[g] = _block([x for x in r3_ok if x.get("genre") == g], [], None)

    usage_keys = (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    )
    usage = {k: sum((r.get("usage") or {}).get(k, 0) for r in ok) for k in usage_keys}
    model = (config or {}).get("model")
    costs = [
        record_cost(r.get("served_by") or model or "", r.get("usage"), r.get("mode") == "batch")
        for r in ok
    ]
    known = [c for c in costs if c is not None]
    total_cost = sum(known) if known and len(known) == len(costs) else None
    per_example = total_cost / len(ok) if total_cost is not None and ok else None
    configured = (config or {}).get("rounds") or present
    full_size = (
        sum(EXPECTED_SIZES[(r, split)] for r in configured)
        if all((r, split) in EXPECTED_SIZES for r in configured)
        else None
    )
    latencies = [r["latency_s"] for r in ok if r.get("latency_s") is not None]

    return {
        "split": split,
        "config": config,
        "rounds": rounds,
        "overall": overall,
        "r3_genres": genres,
        "per_class": per_class(ok),
        "macro_f1": statistics.fmean(c["f1"] for c in per_class(ok).values()) if ok else None,
        "confusion": confusion(ok),
        "usage": usage,
        "output_tokens_per_example": usage["output_tokens"] / len(ok) if ok else None,
        "cost_usd": total_cost,
        "cost_per_example_usd": per_example,
        "projected_full_split_cost_usd": (
            per_example * full_size if per_example is not None and full_size else None
        ),
        "median_latency_s": statistics.median(latencies) if latencies else None,
        "complete": all(b["complete"] for b in rounds.values()) and bool(rounds),
    }
