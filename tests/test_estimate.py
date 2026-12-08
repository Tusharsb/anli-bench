import json

import pytest
from conftest import FakeAnthropicClient, anthropic_backend

from anli_bench import cli
from anli_bench.config import RunConfig
from anli_bench.data import load
from anli_bench.estimate import (
    TokenProfile,
    find_pilot,
    measure_input,
    profile_from_records,
    render_estimate,
    run_cost,
)
from anli_bench.prompts import render_item
from anli_bench.runner import SpendCap, build_system_prompts, resolve_config

# The fake model reports 200 input and 300 output tokens per request. On claude-fable-5-2
# ($8 / $40 per million) that is $0.0136 per item online and $0.0068 in a batch.
ONLINE, BATCH = 0.0136, 0.0068


@pytest.fixture
def fake_client(monkeypatch):
    client = FakeAnthropicClient()
    client.messages.batches.status = "ended"
    monkeypatch.setattr(cli, "make_backend", lambda cfg: anthropic_backend(cfg, client))
    return client


def _run(data_dir, runs, *extra):
    return cli.main(["run", "--data-dir", str(data_dir), "--runs-root", str(runs), *extra])


def test_profile_skips_errors():
    recs = [
        {"usage": {"input_tokens": 100, "output_tokens": 10}},
        {"usage": {"input_tokens": 300, "output_tokens": 30}},
        {"error": "overloaded", "usage": None},
    ]
    prof = profile_from_records(recs, "x")
    assert prof.n == 2 and prof.input_tokens == 200 and prof.output_tokens == 20
    assert profile_from_records([{"error": "e"}]) is None


def test_find_pilot_matches_settings_not_split_or_sample(tmp_path, data_dir, fake_client):
    runs = tmp_path / "runs"
    assert _run(data_dir, runs, "--limit", "4", "--yes") == 0
    test_cfg = resolve_config(RunConfig(split="test", limit=None, seed=3))
    pilot = find_pilot(runs, test_cfg)
    assert pilot.n == 12 and pilot.output_tokens == 300 and "dev" in pilot.source
    assert find_pilot(runs, resolve_config(RunConfig(effort="low"))) is None
    assert find_pilot(runs, resolve_config(RunConfig(shots=3))) is None
    assert run_cost(test_cfg, 3200, True, pilot) == pytest.approx(3200 * BATCH)
    assert run_cost(test_cfg, 3200, True, None) is None


def test_measure_input_counts_a_sample_then_scales(data_dir):
    client = FakeAnthropicClient()
    cfg = resolve_config(RunConfig())
    examples = load(cfg.rounds, "dev", data_dir)
    systems = build_system_prompts(cfg, data_dir)
    prof = measure_input(
        anthropic_backend(cfg, client), systems, examples, cache_system=False, sample=10
    )
    assert len(client.messages.counted) == 10
    assert "counted by the API on 10 items" in prof.source
    # The fake counts one token per 4 characters, so the scaled mean is a quarter of the
    # mean request length over all items (up to rounding in the sample).
    mean_chars = sum(
        len(systems[ex.round]) + len(render_item(ex.premise, ex.hypothesis)) for ex in examples
    ) / len(examples)
    assert prof.input_tokens == pytest.approx(mean_chars / 4, rel=0.02)
    assert prof.output_tokens is None

    off = measure_input(
        anthropic_backend(cfg, client), systems, examples, cache_system=False, sample=0
    )
    assert "approximated" in off.source and len(client.messages.counted) == 10


def test_backend_without_counting_falls_back(data_dir):
    from anli_bench.runner import make_backend

    cfg = resolve_config(RunConfig(model="local", options={"base_url": "http://localhost:1/v1"}))
    examples = load(cfg.rounds, "dev", data_dir)
    prof = measure_input(
        make_backend(cfg), build_system_prompts(cfg, data_dir), examples, cache_system=False
    )
    assert "approximated" in prof.source


def test_render_without_price_gives_tokens_only():
    cfg = resolve_config(RunConfig(model="local", options={"base_url": "http://x/v1"}))
    md = render_estimate(cfg, TokenProfile(250, None, source="s"), None, [1000], False)
    assert "No price is known" in md and "$" not in md


def test_estimate_command_before_and_after_a_pilot(tmp_path, data_dir, fake_client, capsys):
    runs = tmp_path / "runs"
    est = ["estimate", "--data-dir", str(data_dir), "--runs-root", str(runs)]
    assert cli.main(est) == 0
    out = capsys.readouterr().out
    assert "unknown until a pilot" in out and "counted by the API on 30" in out
    assert "| 1,000 (assumed) |" in out and "Full test: 3,200, batch" in out
    assert fake_client.messages.calls == []  # counting only, no model requests

    assert _run(data_dir, runs, "--limit", "20", "--yes") == 0
    capsys.readouterr()
    assert cli.main([*est, "--out", str(tmp_path / "est.md")]) == 0
    out = capsys.readouterr().out
    assert "300 tokens per item, measured over 60 items" in out
    row = next(line for line in out.splitlines() if "(measured)" in line)
    pilot, sample, full = 60 * ONLINE, 300 * ONLINE, 3200 * BATCH
    expected = [pilot, sample, full, full, 2 * sample + full, pilot + 2 * full]
    assert row == "| 300 (measured) | " + " | ".join(f"${x:,.2f}" for x in expected) + " |"
    assert "(assumed)" not in out
    assert (tmp_path / "est.md").read_text() == out.rstrip("\n") + "\n"


def test_auto_mode_batches_large_runs_only(tmp_path, data_dir, fake_client, capsys):
    runs = tmp_path / "runs"
    assert _run(data_dir, runs, "--limit", "10", "--yes") == 0
    assert len(fake_client.messages.calls) == 30 and not fake_client.messages.batches.created
    assert "mode=online" in capsys.readouterr().err

    assert _run(data_dir, runs, "--split", "test", "--yes") == 0
    err = capsys.readouterr().err
    assert "mode=batch" in err and "estimated cost: $21.76" in err
    assert len(fake_client.messages.batches.created[0]) == 3200
    assert len(fake_client.messages.calls) == 30


def test_spend_cap_stops_an_online_run(tmp_path, data_dir, fake_client, capsys):
    runs = tmp_path / "runs"
    args = ["--limit", "6", "--concurrency", "1", "--max-cost", "0.05", "--yes"]
    assert _run(data_dir, runs, *args) == 1
    assert "reached --max-cost $0.05; 14 items not sent" in capsys.readouterr().err
    assert len(fake_client.messages.calls) == 4  # 4 x $0.0136 >= $0.05

    # Rerunning continues where it stopped.
    assert _run(data_dir, runs, "--limit", "6", "--yes") == 0
    assert len(fake_client.messages.calls) == 18


def test_max_cost_refuses_runs_estimated_above_it(tmp_path, data_dir, fake_client, capsys):
    runs = tmp_path / "runs"
    test_run = ["--split", "test", "--yes"]
    # No pilot yet: a batch cannot be stopped once submitted, so it is refused.
    assert _run(data_dir, runs, *test_run, "--max-cost", "100") == 2
    assert "Run a pilot first" in capsys.readouterr().err

    assert _run(data_dir, runs, "--limit", "5", "--yes") == 0
    capsys.readouterr()
    assert _run(data_dir, runs, *test_run, "--max-cost", "20") == 2
    assert "estimated at $21.76, above --max-cost $20.00" in capsys.readouterr().err
    assert not fake_client.messages.batches.created

    assert _run(data_dir, runs, *test_run, "--max-cost", "25") == 0
    assert len(fake_client.messages.batches.created[0]) == 3200


def test_spend_cap_counts_batch_prices():
    cap = SpendCap(1.0, "claude-fable-5-2")
    usage = {"input_tokens": 200, "output_tokens": 300}
    cap.add({"usage": usage, "mode": "batch"})
    cap.add({"error": "x"})
    assert cap.spent == pytest.approx(BATCH) and not cap.reached


def test_dry_run_shows_the_estimate(tmp_path, data_dir, fake_client, capsys):
    runs = tmp_path / "runs"
    assert _run(data_dir, runs, "--limit", "2", "--yes") == 0
    capsys.readouterr()
    assert _run(data_dir, runs, "--split", "test", "--dry-run") == 0
    out = capsys.readouterr().out
    assert "3200 still to run (batch)" in out and "estimated cost: $21.76" in out
    summary = json.loads(next(runs.glob("*_dev_*")).joinpath("summary.json").read_text())
    assert summary["overall"]["n"] == 6
