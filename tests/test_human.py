import json

import pytest

from anli_bench import cli, human


class Script:
    """Feeds typed answers and advances a fake clock by a set time per prompt."""

    def __init__(self, steps):
        self.steps = list(steps)  # (seconds spent before typing, text typed)
        self.now = 100.0
        self.prompts = []

    def clock(self):
        return self.now

    def ask(self, prompt):
        self.prompts.append(prompt)
        seconds, text = self.steps.pop(0)
        self.now += seconds
        return text


@pytest.fixture
def terminal(monkeypatch):
    monkeypatch.setattr(human, "require_terminal", lambda: True)


def _session(monkeypatch, steps):
    script = Script(steps)
    monkeypatch.setattr(human, "_clock", script.clock)
    monkeypatch.setattr("builtins.input", script.ask)
    return script


def test_human_session_times_reading_and_reasoning(
    tmp_path, data_dir, terminal, monkeypatch, capsys
):
    runs = tmp_path / "runs"
    # Synthetic items cycle gold e, n, c; per round with --limit 1 we answer each item.
    steps = []
    for _ in range(3):
        steps += [(12.0, ""), (4.0, "x"), (1.0, "e")]  # read 12 s, a typo, then answer
    script = _session(monkeypatch, steps)
    args = ["human", "--data-dir", str(data_dir), "--runs-root", str(runs), "--limit", "1"]
    assert cli.main([*args, "--name", "ana"]) == 0
    run_dir = runs / "human-ana_dev_seed-0"
    recs = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text().splitlines()]
    assert len(recs) == 3 and not script.steps
    assert all(
        r["read_s"] == 12.0 and r["decide_s"] == 5.0 and r["latency_s"] == 17.0 for r in recs
    )
    assert {r["served_by"] for r in recs} == {"human:ana"} and recs[0]["usage"] is None
    assert "premise" not in json.dumps(recs).lower()  # no dataset text is stored
    out = capsys.readouterr().out
    assert "reasoning (from finishing reading to answering) median 5.0 s" in out
    assert "Tokens and cost" not in out
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["timing"]["kind"] == "human" and summary["overall"]["n"] == 3


def test_human_session_stops_and_resumes(tmp_path, data_dir, terminal, monkeypatch, capsys):
    runs = tmp_path / "runs"
    args = ["human", "--data-dir", str(data_dir), "--runs-root", str(runs), "--limit", "2"]
    _session(monkeypatch, [(5.0, ""), (2.0, "c"), (3.0, "q")])
    assert cli.main(args) == 0
    assert "1 answered, 5 left for next time." in capsys.readouterr().out
    run_dir = runs / "human-me_dev_seed-0"
    assert len((run_dir / "predictions.jsonl").read_text().splitlines()) == 1

    script = _session(monkeypatch, [(1.0, ""), (1.0, "n")] * 5)
    assert cli.main(args) == 0
    assert not script.steps
    assert len((run_dir / "predictions.jsonl").read_text().splitlines()) == 6

    _session(monkeypatch, [])
    assert cli.main(args) == 0
    assert "already answered" in capsys.readouterr().out


def test_human_needs_a_terminal(tmp_path, data_dir, monkeypatch, capsys):
    monkeypatch.setattr(human, "require_terminal", lambda: False)
    assert cli.main(["human", "--data-dir", str(data_dir)]) == 2
    assert "interactive" in capsys.readouterr().err


def test_compare_human_with_model_on_shared_items(
    tmp_path, data_dir, terminal, monkeypatch, capsys
):
    from conftest import FakeAnthropicClient, anthropic_backend

    client = FakeAnthropicClient()
    monkeypatch.setattr(cli, "make_backend", lambda cfg: anthropic_backend(cfg, client))
    runs = tmp_path / "runs"
    assert (
        cli.main(
            ["run", "--data-dir", str(data_dir), "--runs-root", str(runs), "--limit", "4", "--yes"]
        )
        == 0
    )
    # The person answers 2 items per round, all "entailment", with 8 s of reasoning each.
    _session(monkeypatch, [(10.0, ""), (8.0, "e")] * 6)
    assert (
        cli.main(["human", "--data-dir", str(data_dir), "--runs-root", str(runs), "--limit", "2"])
        == 0
    )
    capsys.readouterr()
    model_dir = next(runs.glob("claude-*"))
    human_dir = runs / "human-me_dev_seed-0"
    assert cli.main(["compare", str(human_dir), str(model_dir), "--think-budget", "10"]) == 0
    table = capsys.readouterr().out
    assert "| Think ≤ 10 s |" in table
    human_row = next(line for line in table.splitlines() if "human:me" in line)
    assert "| 8.0 | 8.0 | 100% |" in human_row
    # The fake model's times are not measured precisely; its row still compares on the
    # 6 items both answered.
    model_row = next(line for line in table.splitlines() if "claude-fable-5-2" in line)
    assert model_row.count("|") == human_row.count("|")
    assert human.default_run_name(human.human_config("a b", "dev", ["r1"], 1, 0)) == (
        "human-a-b_dev_seed-0"
    )
