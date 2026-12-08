import pytest

from anli_bench.metrics import mcnemar_exact, summarize, wilson_ci
from anli_bench.pricing import record_cost


def test_wilson_ci_known_value():
    lo, hi = wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4)
    assert hi == pytest.approx(0.5962, abs=1e-4)
    assert wilson_ci(0, 0) == (0.0, 0.0)
    assert wilson_ci(10, 10)[1] == pytest.approx(1.0)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)


def _rec(uid, rnd, gold, pred, **kw):
    usage = {"input_tokens": 1000, "output_tokens": 1000}
    base = {
        "uid": uid,
        "round": rnd,
        "split": "dev",
        "genre": kw.pop("genre", None),
        "gold": gold,
        "pred": pred,
        "correct": pred == gold,
        "stop_reason": "end_turn",
        "served_by": "claude-fable-5-2",
        "usage": usage,
        "mode": "online",
        "error": None,
    }
    base.update(kw)
    return base


def test_summarize_counts_and_conventions():
    recs = [
        _rec("a", "r1", "entailment", "entailment"),
        _rec("b", "r1", "neutral", "contradiction"),
        _rec("c", "r1", "contradiction", None, stop_reason="refusal"),
        _rec("d", "r1", "neutral", None, stop_reason="max_tokens"),
        _rec("e", "r1", "neutral", None, error="RateLimitError: x", usage=None),
        _rec("f", "r3", "neutral", "neutral", genre="news"),
        _rec("g", "r3", "entailment", "neutral", genre="fiction", mode="batch"),
    ]
    s = summarize(recs, {"model": "claude-fable-5-2", "split": "dev", "rounds": ["r1", "r3"]})
    r1 = s["rounds"]["r1"]
    # The API error is excluded; the refusal and the truncated answer count as wrong.
    assert r1["n"] == 4 and r1["correct"] == 1 and r1["accuracy"] == 0.25
    assert r1["refusals"] == 1 and r1["truncated"] == 1 and r1["unparsed"] == 1
    assert r1["api_errors"] == 1 and r1["expected"] == 1000 and not r1["complete"]
    assert s["overall"]["n"] == 6 and s["overall"]["correct"] == 2
    assert not s["complete"]
    assert s["r3_genres"]["news"]["accuracy"] == 1.0
    assert s["confusion"]["contradiction"]["none"] == 1
    assert s["per_class"]["entailment"]["recall"] == 0.5
    # 5 online items at $0.048 each, 1 batch item at half price.
    assert s["cost_usd"] == pytest.approx(5 * 0.048 + 0.024)
    assert s["projected_full_split_cost_usd"] == pytest.approx(s["cost_per_example_usd"] * 2200)


def test_summarize_unknown_price_gives_no_cost():
    s = summarize([_rec("a", "r1", "neutral", "neutral", served_by="some-other-model")], {})
    assert s["cost_usd"] is None


def test_record_cost():
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_read_input_tokens": 0}
    assert record_cost("claude-fable-5-2", usage) == pytest.approx(48.0)
    assert record_cost("claude-fable-5-2", usage, batch=True) == pytest.approx(24.0)
    assert record_cost("unknown", usage) is None


def test_timing_fits_output_speed():
    from anli_bench.metrics import timing

    # 100 tokens/s after 0.5 s fixed time, for 200..2,000 output tokens.
    recs = [
        {"usage": {"output_tokens": t}, "latency_s": 0.5 + t / 100} for t in range(200, 2001, 200)
    ]
    recs.append({"usage": {"output_tokens": 50}, "latency_s": None})  # batch: no time
    t = timing(recs)
    assert t["n"] == 10 and t["max_s"] == pytest.approx(20.5)
    assert t["output_tokens_per_s"] == pytest.approx(100)
    assert t["fixed_s"] == pytest.approx(0.5)
    assert t["think_p90_s"] == pytest.approx(18.0)  # 9th of 10: 1,800 tokens
    assert t["p90_s"] == pytest.approx(18.5)
    assert timing([{"usage": {"output_tokens": 5}, "latency_s": None}]) is None
    # Identical token counts cannot be fitted; percentiles are still reported.
    same = timing([{"usage": {"output_tokens": 300}, "latency_s": 2.0}] * 6)
    assert same["output_tokens_per_s"] is None and same["median_s"] == 2.0
