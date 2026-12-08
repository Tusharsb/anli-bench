import json

import pytest
from conftest import FakeAnthropicClient, anthropic_backend

from anli_bench import cli
from anli_bench.leaderboard import END, START


@pytest.fixture
def fake_client(monkeypatch):
    client = FakeAnthropicClient()
    client.messages.batches.status = "ended"
    monkeypatch.setattr(cli, "make_backend", lambda cfg: anthropic_backend(cfg, client))
    return client


def test_run_score_compare(tmp_path, data_dir, fake_client, capsys):
    a = tmp_path / "runs" / "a"
    b = tmp_path / "runs" / "b"
    common = ["run", "--data-dir", str(data_dir), "--limit", "6", "--yes"]
    assert cli.main([*common, "--run-dir", str(a)]) == 0
    out = capsys.readouterr().out
    assert "# ANLI dev results: `claude-fable-5-2`" in out and "Partial run" in out
    summary = json.loads((a / "summary.json").read_text())
    assert summary["overall"]["n"] == 18 and summary["config"]["effort"] == "high"

    assert cli.main([*common, "--run-dir", str(b), "--mode", "batch", "--effort", "low"]) == 0
    assert json.loads((b / "summary.json").read_text())["overall"]["n"] == 18
    capsys.readouterr()

    assert cli.main(["compare", str(a), str(b), "--out", str(tmp_path / "cmp.md")]) == 0
    table = capsys.readouterr().out
    assert "| a | dev | claude-fable-5-2 | high |" in table and "+0.0" in table


def test_contributor_flow_export_validate_leaderboard(tmp_path, data_dir, fake_client, capsys):
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n\n{START}\nold table\n{END}\n\nFooter\n")
    results = tmp_path / "results"
    entry = results / "claude-fable-5-2_effort-high"

    for split in ("test", "dev"):
        run_dir = tmp_path / "runs" / split
        args = ["run", "--data-dir", str(data_dir), "--split", split, "--run-dir", str(run_dir)]
        assert cli.main([*args, "--yes"]) == 0
        meta_args = ["--name", "Claude Fable 5.2", "--provider", "Anthropic"]
        assert cli.main(["export", str(run_dir), str(entry), *meta_args]) == 0
    capsys.readouterr()

    # Not valid until the submitter is named.
    assert cli.main(["validate", "--results", str(results), "--data-dir", str(data_dir)]) == 1
    assert "submitted_by" in capsys.readouterr().out
    assert (
        cli.main(["export", str(tmp_path / "runs" / "dev"), str(entry), "--submitted-by", "me"])
        == 0
    )
    assert cli.main(["validate", "--results", str(results), "--data-dir", str(data_dir)]) == 0

    lb = ["leaderboard", "--results", str(results), "--readme", str(readme)]
    assert cli.main([*lb, "--check"]) == 1
    assert cli.main(lb) == 0
    assert cli.main([*lb, "--check"]) == 0
    text = readme.read_text()
    assert "old table" not in text and text.endswith("Footer\n")
    row = next(line for line in text.splitlines() if "Claude Fable 5.2" in line)
    # The fake model gets every contradiction wrong: 2/3 correct in each round.
    assert "| 1 | [Claude Fable 5.2](" in row and "| **66.7** |" in row
    assert "effort high, zero-shot" in row and "66.7 / 66.7 / 66.7" in row

    # Tampering with a prediction is caught.
    preds = entry / "test" / "predictions.jsonl"
    lines = preds.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["correct"] = not rec["correct"]
    preds.write_text("\n".join([json.dumps(rec), *lines[1:]]) + "\n")
    assert cli.main(["validate", str(entry), "--data-dir", str(data_dir)]) == 1
    assert "disagree" in capsys.readouterr().out


def test_dry_run_sends_nothing(tmp_path, data_dir, fake_client, capsys):
    run_dir = tmp_path / "dry"
    args = ["run", "--data-dir", str(data_dir), "--run-dir", str(run_dir), "--dry-run"]
    assert cli.main([*args, "--split", "test"]) == 0
    captured = capsys.readouterr()
    assert "3200 selected, 3200 still to run" in captured.out
    assert '"json_schema"' in captured.out and "effort=high" in captured.out
    assert "test split" in captured.err
    assert not run_dir.exists()
    assert fake_client.messages.calls == []


def test_large_run_needs_confirmation(tmp_path, data_dir, fake_client, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    rc = cli.main(["run", "--data-dir", str(data_dir), "--run-dir", str(tmp_path / "big")])
    assert rc == 2 and "--yes" in capsys.readouterr().err
    assert fake_client.messages.calls == []


def test_bad_backend_options_are_reported(tmp_path, data_dir, capsys):
    rc = cli.main(["run", "--data-dir", str(data_dir), "--opt", "nonsense=1", "--dry-run"])
    assert rc == 2 and "does not accept options" in capsys.readouterr().err
    rc = cli.main(["run", "--data-dir", str(data_dir), "--model", "gpt-x", "--mode", "batch"])
    assert rc == 2 and "no batch mode" in capsys.readouterr().err


def test_openai_dry_run_without_credentials(tmp_path, data_dir, capsys, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    args = ["run", "--data-dir", str(data_dir), "--model", "llama-3.1-8b-instruct", "--dry-run"]
    assert cli.main([*args, "--opt", "base_url=http://localhost:8000/v1", "--freeform"]) == 0
    out = capsys.readouterr().out
    assert "backend:   openai" in out and "max_completion_tokens" in out
    assert "runs/llama-3.1-8b-instruct_dev_prompt-v1_effort-default_shots-0_freeform" in out


def test_backends_command(capsys):
    assert cli.main(["backends"]) == 0
    out = capsys.readouterr().out
    assert "anthropic" in out and "openai" in out


def test_entry_without_dev_is_valid_and_ranked(tmp_path, data_dir, fake_client, capsys):
    results = tmp_path / "results"
    entry = results / "claude-fable-5-2_effort-high"
    run_dir = tmp_path / "runs" / "test"
    args = ["run", "--data-dir", str(data_dir), "--split", "test", "--run-dir", str(run_dir)]
    assert cli.main([*args, "--yes"]) == 0
    meta = ["--name", "Claude Fable 5.2", "--provider", "Anthropic", "--submitted-by", "me"]
    assert cli.main(["export", str(run_dir), str(entry), *meta]) == 0
    assert cli.main(["validate", "--results", str(results), "--data-dir", str(data_dir)]) == 0
    capsys.readouterr()
    assert cli.main(["leaderboard", "--results", str(results), "--print"]) == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if "Claude Fable" in line)
    assert "| **66.7** | – |" in row
