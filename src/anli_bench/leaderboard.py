"""Leaderboard entries: layout, validation, and the README table.

An entry is a directory under ``results/``::

    results/<entry>/
        meta.json          who submitted it and how to describe it (see REQUIRED_META)
        test/              an exported run on the full test split (required)
            config.json  prompts.json  predictions.jsonl  summary.json  summary.md
        dev/               the same setup on the dev split (recommended)

``anli-bench validate`` recomputes every score from ``predictions.jsonl`` against the
official labels, so a table row cannot claim more than its predictions show.
``anli-bench leaderboard`` writes the table into README.md between the markers below.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .backends import get_backend_class
from .config import RunConfig
from .data import LABELS, ROUNDS, load
from .metrics import summarize

START = "<!-- LEADERBOARD:START -->"
END = "<!-- LEADERBOARD:END -->"
REQUIRED_META = ("name", "provider", "submitted_by", "date")
SPLIT_DIRS = ("test", "dev")


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _records(split_dir: Path) -> dict[str, dict]:
    recs: dict[str, dict] = {}
    with (split_dir / "predictions.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                recs[rec["uid"]] = rec
    return recs


def _non_identity(cfg: RunConfig) -> frozenset[str]:
    try:
        return get_backend_class(cfg.backend).non_identity_options
    except (ValueError, ImportError):  # a third-party backend that is not installed here
        return frozenset()


def validate_entry(entry: Path, data_dir: Path | None = None) -> list[str]:
    """Return a list of problems; empty means the entry is valid."""
    problems: list[str] = []
    meta_path = entry / "meta.json"
    if not meta_path.exists():
        return [f"{entry}: missing meta.json"]
    meta = _read(meta_path)
    problems += [f"{meta_path}: missing field {k!r}" for k in REQUIRED_META if not meta.get(k)]
    if not (entry / "test").is_dir():
        problems.append(f"{entry}: missing test/ (a full test-split run is required)")

    identities = {}
    for split in SPLIT_DIRS:
        d = entry / split
        if not d.is_dir():
            continue
        missing = [
            n for n in ("config.json", "predictions.jsonl", "summary.json") if not (d / n).exists()
        ]
        if missing:
            problems.append(f"{d}: missing {missing}")
            continue
        cfg = RunConfig.from_dict(_read(d / "config.json")["config"])
        if cfg.split != split:
            problems.append(f"{d}: config split is {cfg.split!r}")
            continue
        ident = cfg.identity()
        ident.pop("split")
        ident["options"] = {
            k: v for k, v in ident["options"].items() if k not in _non_identity(cfg)
        }
        identities[split] = ident

        gold = {ex.uid: ex.label for ex in load(ROUNDS, split, data_dir)}
        recs = _records(d)
        if set(recs) != set(gold):
            problems.append(
                f"{d}: predictions cover {len(set(recs) & set(gold))}/{len(gold)} items"
                + (
                    f", plus {len(set(recs) - set(gold))} unknown uids"
                    if set(recs) - set(gold)
                    else ""
                )
            )
        bad = 0
        for uid, rec in recs.items():
            if uid not in gold:
                continue
            if rec.get("error"):
                problems.append(f"{d}: item {uid} has an API error; rerun to fill it in")
                continue
            pred = rec.get("pred")
            consistent = (
                rec.get("gold") == gold[uid]
                and pred in (*LABELS, None)
                and rec.get("correct") == (pred == gold[uid])
            )
            bad += not consistent
        if bad:
            problems.append(f"{d}: {bad} records disagree with the official labels")

        stored = _read(d / "summary.json")
        fresh = summarize(recs, cfg.to_dict())
        for r in ROUNDS:
            a = (stored.get("rounds", {}).get(r) or {}).get("accuracy")
            b = (fresh["rounds"].get(r) or {}).get("accuracy")
            if a is None or b is None or not math.isclose(a, b, abs_tol=1e-9):
                problems.append(f"{d}: summary.json {r} accuracy {a} != recomputed {b}")
    if len(identities) == 2 and identities["test"] != identities["dev"]:
        problems.append(f"{entry}: dev and test runs use different settings")
    return problems


def _setup(cfg: dict) -> str:
    parts = [f"effort {cfg.get('effort') or 'default'}"]
    parts.append("zero-shot" if not cfg.get("shots") else f"{cfg['shots']}-shot")
    parts.append(f"prompt {cfg.get('prompt')}")
    return ", ".join(parts)


def collect_entries(results: Path) -> list[dict]:
    entries = []
    for entry in (
        sorted(p for p in Path(results).iterdir() if p.is_dir()) if results.exists() else []
    ):
        test = entry / "test" / "summary.json"
        if not (entry / "meta.json").exists() or not test.exists():
            continue
        dev = entry / "dev" / "summary.json"
        entries.append(
            {
                "dir": entry,
                "meta": _read(entry / "meta.json"),
                "test": _read(test),
                "dev": _read(dev) if dev.exists() else None,
            }
        )
    return entries


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def render_table(entries: list[dict], results_rel: str = "results") -> str:
    """Markdown leaderboard, best test ANLI accuracy first. Only complete test runs rank."""
    ranked = [e for e in entries if e["test"].get("complete")]
    ranked.sort(key=lambda e: -(e["test"]["overall"]["accuracy"] or 0))
    lines = [
        "| # | Model | Provider | Setup | A1 | A2 | A3 | ANLI | Dev A1 / A2 / A3 | Submitted |",
        "|---:|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    if not ranked:
        lines.append(
            "| – | *No results yet. See [Contributing results](#contributing-results).* "
            "| | | | | | | | |"
        )
    for i, e in enumerate(ranked, 1):
        t, m = e["test"], e["meta"]
        cfg = t.get("config") or {}
        link = f"{results_rel}/{e['dir'].name}/test/summary.md"
        acc = [_pct((t["rounds"].get(r) or {}).get("accuracy")) for r in ROUNDS]
        dev = "–"
        if e["dev"] and e["dev"].get("complete"):
            dev = " / ".join(
                _pct((e["dev"]["rounds"].get(r) or {}).get("accuracy")) for r in ROUNDS
            )
        lines.append(
            f"| {i} | [{m['name']}]({link}) | {m['provider']} | {_setup(cfg)} | "
            + " | ".join(acc)
            + f" | **{_pct(t['overall']['accuracy'])}** | {dev} | {m['date']} |"
        )
    return "\n".join(lines)


def update_readme(readme: Path, table: str) -> bool:
    """Replace the text between the markers. Returns True if the file changed."""
    text = readme.read_text()
    if START not in text or END not in text:
        raise ValueError(f"{readme} has no {START} / {END} markers")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    new = f"{head}{START}\n{table}\n{END}{tail}"
    if new == text:
        return False
    readme.write_text(new)
    return True


def readme_in_sync(readme: Path, table: str) -> bool:
    text = readme.read_text()
    return f"{START}\n{table}\n{END}" in text
