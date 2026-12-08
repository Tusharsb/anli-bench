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


def _quantile(sorted_xs: list[float], q: float) -> float:
    """Nearest-rank quantile of an already sorted, non-empty list."""
    return sorted_xs[max(0, math.ceil(q * len(sorted_xs)) - 1)]


def timing(ok: list[dict]) -> dict | None:
    """Time per item, and thinking time: the part of it spent reasoning.

    For a model, each online request takes about ``fixed + output_tokens / speed`` seconds:
    a fixed part (time to first token and the network) plus generation. A straight-line fit
    of seconds against output tokens separates the two, and an item's thinking time is
    estimated as its output tokens divided by the fitted speed (the answer itself is a few
    tokens). Batch records have no times.

    For a person (``anli-bench human``), thinking time is measured directly: the time from
    finishing reading to answering (``decide_s``).
    """
    human = [r for r in ok if r.get("decide_s") is not None]
    if human:
        total = sorted(float(r["latency_s"]) for r in human)
        think = sorted(float(r["decide_s"]) for r in human)
        return {
            "kind": "human",
            "n": len(human),
            "median_s": statistics.median(total),
            "p90_s": _quantile(total, 0.9),
            "max_s": total[-1],
            "read_median_s": statistics.median(float(r["read_s"]) for r in human),
            "fixed_s": None,
            "output_tokens_per_s": None,
            "think_median_s": statistics.median(think),
            "think_p90_s": _quantile(think, 0.9),
        }

    pts = [
        (float(r["usage"]["output_tokens"]), float(r["latency_s"]))
        for r in ok
        if r.get("latency_s") is not None and (r.get("usage") or {}).get("output_tokens")
    ]
    if not pts:
        return None
    secs = sorted(t for _, t in pts)
    out: dict = {
        "kind": "model",
        "n": len(pts),
        "median_s": statistics.median(secs),
        "p90_s": _quantile(secs, 0.9),
        "max_s": secs[-1],
        "fixed_s": None,
        "output_tokens_per_s": None,
        "think_median_s": None,
        "think_p90_s": None,
    }
    if len(pts) >= 5:
        try:
            slope, intercept = statistics.linear_regression(
                [x for x, _ in pts], [y for _, y in pts]
            )
        except statistics.StatisticsError:  # every request had the same token count
            return out
        if slope > 0:
            think = sorted(x * slope for x, _ in pts)
            out.update(
                fixed_s=intercept,
                output_tokens_per_s=1 / slope,
                think_median_s=statistics.median(think),
                think_p90_s=_quantile(think, 0.9),
            )
    return out


def think_seconds(records: dict[str, dict], t: dict | None) -> dict[str, float]:
    """Thinking time per uid, measured (people) or estimated from tokens (models)."""
    if not t:
        return {}
    if t["kind"] == "human":
        return {u: r["decide_s"] for u, r in records.items() if r.get("decide_s") is not None}
    speed = t.get("output_tokens_per_s")
    if not speed:
        return {}
    return {
        u: r["usage"]["output_tokens"] / speed
        for u, r in records.items()
        if not r.get("error") and (r.get("usage") or {}).get("output_tokens") is not None
    }


def _block(ok: list[dict], errors: list[dict], expected: int | None) -> dict:
    n = len(ok)
    correct = sum(1 for r in ok if r.get("correct"))
    lo, hi = wilson_ci(correct, n)
    out_tokens = [
        r["usage"]["output_tokens"]
        for r in ok
        if (r.get("usage") or {}).get("output_tokens") is not None
    ]
    return {
        "n": n,
        "output_tokens_per_item": statistics.fmean(out_tokens) if out_tokens else None,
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
        "timing": timing(ok),
        "complete": all(b["complete"] for b in rounds.values()) and bool(rounds),
    }
