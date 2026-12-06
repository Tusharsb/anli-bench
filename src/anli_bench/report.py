"""Markdown reports: one run, and a comparison of runs."""

from __future__ import annotations

from .data import LABELS
from .metrics import ROUND_NAMES, mcnemar_exact


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def _ci(ci: list[float] | None) -> str:
    return "–" if not ci else f"{100 * ci[0]:.1f}–{100 * ci[1]:.1f}"


def _n(block: dict) -> str:
    exp = block.get("expected")
    return f"{block['n']}" if exp is None or block["n"] == exp else f"{block['n']}/{exp}"


def _money(x: float | None) -> str:
    return "unknown" if x is None else f"${x:,.2f}" if x >= 0.1 else f"${x:,.4f}"


def render_summary(summary: dict) -> str:
    cfg = summary.get("config") or {}
    out = [f"# ANLI {summary['split']} results: `{cfg.get('model', '?')}`", ""]
    if not summary["complete"]:
        out += [
            "> **Partial run.** Not every item of the split has a scored answer (see N). "
            "Do not report these numbers as full-split results.",
            "",
        ]

    out += [
        "| Round | N | Accuracy (%) | 95% CI | Refusals | Unparsed | Truncated | API errors |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    rows = [(ROUND_NAMES[r], b) for r, b in summary["rounds"].items()]
    rows.append(("**ANLI (all)**", summary["overall"]))
    for name, b in rows:
        out.append(
            f"| {name} | {_n(b)} | {_pct(b['accuracy'])} | {_ci(b['ci95'])} | {b['refusals']} | "
            f"{b['unparsed']} | {b['truncated']} | {b['api_errors']} |"
        )
    fell_back = summary["overall"]["fell_back"]
    if fell_back:
        out += [
            "",
            f"**{fell_back} answers came from a fallback model**, not `{cfg.get('model')}` "
            "(server-side refusal fallback was on).",
        ]

    out += [
        "",
        "## Per-class scores (all rounds)",
        "",
        "| Label | Precision | Recall | F1 | Support |",
    ]
    out.append("|---|---:|---:|---:|---:|")
    for lab, c in summary["per_class"].items():
        out.append(
            f"| {lab} | {_pct(c['precision'])} | {_pct(c['recall'])} | {_pct(c['f1'])} | "
            f"{c['support']} |"
        )
    out += ["", f"Macro F1: {_pct(summary['macro_f1'])}", ""]

    out += ["## Confusion matrix (rows: gold, columns: predicted)", ""]
    cols = (*LABELS, "none")
    out.append("| gold \\ pred | " + " | ".join(cols) + " |")
    out.append("|---|" + "---:|" * len(cols))
    for g, row in summary["confusion"].items():
        out.append(f"| {g} | " + " | ".join(str(row[p]) for p in cols) + " |")

    if summary["r3_genres"]:
        out += [
            "",
            "## A3 by genre",
            "",
            "| Genre | N | Accuracy (%) | 95% CI |",
            "|---|---:|---:|---|",
        ]
        for g, b in summary["r3_genres"].items():
            out.append(f"| {g} | {b['n']} | {_pct(b['accuracy'])} | {_ci(b['ci95'])} |")

    u = summary["usage"]
    out += [
        "",
        "## Tokens and cost",
        "",
        f"- Input tokens: {u['input_tokens']:,} (cache write {u['cache_creation_input_tokens']:,}, "
        f"cache read {u['cache_read_input_tokens']:,})",
        f"- Output tokens (thinking + answer): {u['output_tokens']:,}"
        + (
            f" ({summary['output_tokens_per_example']:,.0f} per item)"
            if summary["output_tokens_per_example"] is not None
            else ""
        ),
        f"- Estimated cost: {_money(summary['cost_usd'])} "
        f"({_money(summary['cost_per_example_usd'])} per item, list prices)",
    ]
    if not summary["complete"] and summary["projected_full_split_cost_usd"] is not None:
        out.append(
            f"- Projected cost for the full split at this rate: "
            f"{_money(summary['projected_full_split_cost_usd'])}"
        )
    if summary["median_latency_s"] is not None:
        out.append(f"- Median latency per request: {summary['median_latency_s']:.1f} s")

    out += ["", "## Configuration", "", "| Setting | Value |", "|---|---|"]
    for k in (
        "model",
        "split",
        "rounds",
        "prompt",
        "effort",
        "shots",
        "structured",
        "max_tokens",
        "fallback",
        "seed",
        "limit",
    ):
        if k in cfg:
            out.append(f"| {k} | `{cfg[k]}` |")
    out.append("")
    return "\n".join(out)


def render_comparison(runs: list[tuple[str, dict, dict[str, dict]]]) -> str:
    """Compare runs. ``runs`` holds (name, summary, records) tuples.

    The p-value is an exact McNemar test on the items both runs scored, against the first
    run with the same split.
    """
    out = [
        "| Run | Split | Model | Effort | Shots | A1 | A2 | A3 | ANLI | Out tok/item | $/item "
        "| Δ vs first | p (McNemar) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    first_by_split: dict[str, tuple[dict, dict]] = {}
    for name, s, recs in runs:
        cfg = s.get("config") or {}
        acc = {r: s["rounds"].get(r, {}).get("accuracy") for r in ("r1", "r2", "r3")}
        delta = p = "–"
        base = first_by_split.get(s["split"])
        if base is None:
            first_by_split[s["split"]] = (s, recs)
        else:
            base_recs = base[1]
            shared = [
                u
                for u, r in recs.items()
                if not r.get("error") and u in base_recs and not base_recs[u].get("error")
            ]
            if shared:
                b = sum(1 for u in shared if base_recs[u]["correct"] and not recs[u]["correct"])
                c = sum(1 for u in shared if not base_recs[u]["correct"] and recs[u]["correct"])
                delta = f"{100 * (c - b) / len(shared):+.1f}"
                p = f"{mcnemar_exact(b, c):.3g}"
        tok = s["output_tokens_per_example"]
        effort = cfg.get("effort") or "default"
        out.append(
            f"| {name} | {s['split']} | {cfg.get('model', '?')} | {effort} | "
            f"{cfg.get('shots', 0)} | {_pct(acc['r1'])} | {_pct(acc['r2'])} | {_pct(acc['r3'])} | "
            f"{_pct(s['overall']['accuracy'])} | {'–' if tok is None else f'{tok:,.0f}'} | "
            f"{_money(s['cost_per_example_usd'])} | {delta} | {p} |"
        )
    out.append("")
    return "\n".join(out)
