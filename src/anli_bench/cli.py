"""Command line interface for anli-bench (see `anli-bench --help`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from datetime import date
from pathlib import Path

from . import __version__, human, runner
from .backends import FatalBackendError, available_backends, get_backend_class
from .config import DEFAULT_MODEL, RunConfig, parse_option
from .data import ANLI_DIRNAME, ROUNDS, default_data_dir, download, load, subsample
from .estimate import (
    ASSUMED_OUTPUT_TOKENS,
    PILOT_LIMIT,
    find_pilot,
    measure_input,
    render_estimate,
    run_cost,
)
from .leaderboard import (
    collect_entries,
    readme_in_sync,
    render_table,
    update_readme,
    validate_entry,
)
from .metrics import summarize
from .pricing import PRICES
from .prompts import DEFAULT_PROMPT, PROMPTS, render_item
from .report import render_comparison, render_summary
from .runner import (
    PREDICTIONS_FILE,
    ConfigMismatchError,
    Progress,
    SpendCap,
    build_system_prompts,
    choose_mode,
    collect_batches,
    load_config,
    load_records,
    pending,
    prepare_run_dir,
    resolve_config,
    run_online,
    save_prompts,
    submit_batch,
)

CONFIRM_ABOVE = 300  # ask before sending more requests than this, unless --yes


def make_backend(cfg: RunConfig):
    """Create the backend for a run. Tests replace this to inject fake clients."""
    return runner.make_backend(cfg)


def _eprint(*a: object) -> None:
    print(*a, file=sys.stderr)


def _ensure_data(data_dir: Path) -> None:
    if not (data_dir / ANLI_DIRNAME).is_dir():
        _eprint(f"ANLI not found in {data_dir}; downloading v1.0 (19 MB)...")
        download(data_dir)


def _score(run_dir: Path, quiet: bool = False) -> dict:
    cfg = load_config(run_dir)
    summary = summarize(load_records(run_dir), cfg.to_dict())
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    md = render_summary(summary)
    (run_dir / "summary.md").write_text(md)
    if not quiet:
        print(md)
    return summary


def cmd_download(args: argparse.Namespace) -> int:
    root = download(args.data_dir, force=args.force)
    print(f"ANLI v1.0 ready in {root}")
    return 0


def cmd_backends(args: argparse.Namespace) -> int:
    for name, target in sorted(available_backends().items()):
        try:
            cls = get_backend_class(name)
        except Exception as e:  # a broken third-party plugin should not hide the others
            print(f"{name:10s} {target}  (failed to load: {e})")
            continue
        print(f"{name:10s} {target}")
        levels = ", ".join(cls.effort_levels) or "-"
        print(f"{'':10s} effort: {levels}  (default: {cls.default_effort or 'provider default'})")
        print(f"{'':10s} options: {cls.option_defaults or '-'}  batch: {cls.supports_batch}")
    return 0


def _config_from_args(args: argparse.Namespace, split: str, limit: int | None) -> RunConfig:
    return resolve_config(
        RunConfig(
            model=args.model,
            backend=args.backend or "",
            split=split,
            rounds=tuple(args.rounds),
            prompt=args.prompt,
            effort=args.effort,
            shots=args.shots,
            structured=not args.freeform,
            max_tokens=args.max_tokens,
            options=dict(parse_option(o) for o in args.opt),
            limit=limit,
            seed=args.seed,
        )
    )


def _cost_note(cost: float | None, pilot) -> str:
    if cost is None:
        return (
            f"estimated cost: unknown until a run with these settings exists "
            f"(try a pilot: --limit {PILOT_LIMIT})"
        )
    return (
        f"estimated cost: ${cost:,.2f} ({pilot.output_tokens:,.0f} output tokens per item, "
        f"measured over {pilot.n:,} items in {pilot.source})"
    )


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args, args.split, args.limit)
    backend = make_backend(cfg)
    if args.mode == "batch" and not backend.supports_batch:
        _eprint(f"error: backend {backend.name!r} has no batch mode; use --mode online")
        return 2
    data_dir = Path(args.data_dir)
    _ensure_data(data_dir)
    examples = subsample(load(cfg.rounds, cfg.split, data_dir), cfg.limit, cfg.seed)
    non_ident = type(backend).non_identity_options
    run_dir = (
        Path(args.run_dir)
        if args.run_dir
        else Path(args.runs_root) / cfg.default_run_name(non_ident)
    )
    systems = build_system_prompts(cfg, data_dir)

    if cfg.split == "test":
        _eprint(
            "note: this is the ANLI test split. The dataset rules ask that prompts and settings "
            "are chosen on dev, and test is used only to report numbers."
        )

    todo = pending(examples, load_records(run_dir) if run_dir.exists() else {})
    mode = choose_mode(args.mode, backend, len(todo), run_dir)
    pilot = find_pilot(Path(args.runs_root), cfg, extra_dirs=[run_dir])
    cost = run_cost(cfg, len(todo), mode == "batch", pilot)

    if args.max_cost is not None and todo:
        if cfg.model not in PRICES:
            _eprint(f"error: no price is known for {cfg.model}, so --max-cost cannot apply")
            return 2
        if cost is not None and cost > args.max_cost:
            _eprint(
                f"error: this run is estimated at ${cost:,.2f}, above --max-cost "
                f"${args.max_cost:,.2f}. {_cost_note(cost, pilot)}"
            )
            return 2
        if cost is None and mode == "batch":
            _eprint(
                "error: --max-cost cannot stop a batch once it is submitted, and there is no "
                f"run with these settings to estimate its cost from. Run a pilot first "
                f"(--limit {PILOT_LIMIT}), or use --mode online."
            )
            return 2

    if args.dry_run:
        print(f"run dir:   {run_dir}")
        print(f"backend:   {cfg.backend} ({cfg.model}, effort={cfg.effort or 'default'})")
        print(f"examples:  {len(examples)} selected, {len(todo)} still to run ({mode})")
        if todo:
            print(_cost_note(cost, pilot))
        if examples:
            ex = examples[0]
            payload = backend.request_payload(
                systems[ex.round],
                render_item(ex.premise, ex.hypothesis),
                cache_system=cfg.shots > 0,
            )
            print("first request:")
            print(json.dumps(payload, indent=2))
        return 0

    try:
        prepare_run_dir(run_dir, cfg)
        save_prompts(run_dir, systems)
    except ConfigMismatchError as e:
        _eprint(f"error: {e}")
        return 2

    _eprint(
        f"{run_dir}: {len(todo)} of {len(examples)} items to run on {cfg.backend}/{cfg.model} "
        f"(effort={cfg.effort or 'default'}, shots={cfg.shots}, mode={mode})"
    )
    if todo:
        _eprint(_cost_note(cost, pilot))
    if len(todo) > CONFIRM_ABOVE and not args.yes:
        if not sys.stdin.isatty():
            _eprint(f"error: {len(todo)} requests would be sent; pass --yes to confirm")
            return 2
        if input(f"Send {len(todo)} requests ({mode})? [y/N] ").lower() != "y":
            return 1

    cap = SpendCap(args.max_cost, cfg.model) if args.max_cost is not None else None
    if mode == "online":
        if todo:
            asyncio.run(
                run_online(
                    examples,
                    cfg,
                    systems,
                    run_dir,
                    backend,
                    concurrency=args.concurrency,
                    on_record=Progress(len(todo), cfg.model),
                    spend_cap=cap,
                )
            )
    else:
        batch_id = submit_batch(examples, cfg, systems, run_dir, backend)
        if batch_id:
            _eprint(f"submitted batch {batch_id}")
        if args.no_wait:
            _eprint(f"collect results later with: anli-bench collect {run_dir}")
            return 0
        _collect(run_dir, cfg, backend, data_dir, wait=True, poll_s=args.poll)

    summary = _score(run_dir)
    if cap is not None and cap.reached:
        left = len(pending(examples, load_records(run_dir)))
        _eprint(
            f"stopped: estimated spend ${cap.spent:,.2f} reached --max-cost ${cap.limit:,.2f}; "
            f"{left} items not sent. Rerun with a higher --max-cost to continue."
        )
        return 1
    errors = summary["overall"]["api_errors"]
    if errors:
        _eprint(f"{errors} items failed with API errors; rerun the same command to retry them.")
    return 0


def cmd_estimate(args: argparse.Namespace) -> int:
    """Estimate what the pilot, dev and test runs cost. Sends no model requests."""
    cfg = _config_from_args(args, "dev", None)
    backend = make_backend(cfg)
    data_dir = Path(args.data_dir)
    _ensure_data(data_dir)
    pilot = find_pilot(Path(args.runs_root), cfg)
    if pilot is not None:
        input_profile = pilot
    else:
        examples = load(cfg.rounds, "dev", data_dir) + load(cfg.rounds, "test", data_dir)
        input_profile = measure_input(
            backend,
            build_system_prompts(cfg, data_dir),
            examples,
            cache_system=cfg.shots > 0,
            sample=args.count_sample,
            seed=cfg.seed,
        )
    assumed = args.output_tokens or ([] if pilot is not None else list(ASSUMED_OUTPUT_TOKENS))
    md = render_estimate(cfg, input_profile, pilot, assumed, backend.supports_batch)
    print(md)
    if args.out:
        Path(args.out).write_text(md)
    return 0


def _collect(
    run_dir: Path, cfg: RunConfig, backend, data_dir: Path, *, wait: bool, poll_s: float
) -> bool:
    by_uid = {ex.uid: ex for ex in load(cfg.rounds, cfg.split, data_dir)}
    return collect_batches(
        by_uid,
        cfg,
        run_dir,
        backend,
        wait=wait,
        poll_s=poll_s,
        on_status=lambda bid, status: _eprint(f"batch {bid}: {status}"),
    )


def cmd_collect(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    cfg = load_config(run_dir)
    done = _collect(
        run_dir, cfg, make_backend(cfg), Path(args.data_dir), wait=args.wait, poll_s=args.poll
    )
    if not done:
        _eprint("batches still processing; run `anli-bench collect` again later (or pass --wait)")
        return 1
    _score(run_dir)
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    _score(Path(args.run_dir))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    runs = []
    for d in map(Path, args.run_dirs):
        recs = load_records(d)
        runs.append((d.name, summarize(recs, load_config(d).to_dict()), recs))
    md = render_comparison(runs, think_budget_s=args.think_budget)
    print(md)
    if args.out:
        Path(args.out).write_text(md)
    return 0


def cmd_human(args: argparse.Namespace) -> int:
    """Label items yourself, timed: a human baseline to compare models with."""
    if not human.require_terminal():
        _eprint("error: anli-bench human is interactive; run it in a terminal")
        return 2
    data_dir = Path(args.data_dir)
    _ensure_data(data_dir)
    cfg = human.human_config(args.name, args.split, args.rounds, args.limit, args.seed)
    examples = subsample(load(cfg.rounds, cfg.split, data_dir), cfg.limit, cfg.seed)
    run_dir = (
        Path(args.run_dir) if args.run_dir else Path(args.runs_root) / human.default_run_name(cfg)
    )
    try:
        human.prepare_human_dir(run_dir, cfg)
    except human.HumanRunMismatchError as e:
        _eprint(f"error: {e}")
        return 2
    human.run_session(examples, run_dir, name=args.name)
    if load_records(run_dir):
        _score(run_dir)
        _eprint(
            f"saved in {run_dir}. Compare with a model run on the same items:\n"
            f"  anli-bench compare {run_dir} runs/<model-run> --think-budget 10"
        )
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    """Copy a run into a leaderboard entry: results/<entry>/<split>/ plus meta.json."""
    src, entry = Path(args.run_dir), Path(args.entry_dir)
    summary = _score(src, quiet=True)
    cfg = load_config(src)
    if not summary["complete"]:
        _eprint("warning: this run does not cover the full split; it will not be ranked")
    dest = entry / cfg.split
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "prompts.json", PREDICTIONS_FILE, "summary.json", "summary.md"):
        if (src / name).exists():
            shutil.copy2(src / name, dest / name)

    meta_path = entry / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.setdefault("model", cfg.model)
    meta.setdefault("backend", cfg.backend)
    meta.setdefault("date", date.today().isoformat())
    for key in ("name", "provider", "submitted_by", "parameters", "notes"):
        value = getattr(args, key)
        if value is not None:
            meta[key] = value
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"exported {src} -> {dest}")
    missing = [k for k in ("name", "provider", "submitted_by") if not meta.get(k)]
    if missing:
        flags = ", ".join("--" + k.replace("_", "-") for k in missing)
        _eprint(f"meta.json still needs: {flags}")
    return 0


def _entry_dirs(paths: list[str], results: Path) -> list[Path]:
    if paths:
        return [Path(p) for p in paths]
    return sorted(p for p in results.iterdir() if p.is_dir()) if results.exists() else []


def cmd_validate(args: argparse.Namespace) -> int:
    entries = _entry_dirs(args.entries, Path(args.results))
    failed = 0
    for entry in entries:
        problems = validate_entry(entry, Path(args.data_dir))
        if problems:
            failed += 1
            for p in problems:
                print(f"FAIL {p}")
        else:
            print(f"ok   {entry}")
    if not entries:
        print(f"no entries in {args.results}")
    return 1 if failed else 0


def cmd_leaderboard(args: argparse.Namespace) -> int:
    table = render_table(collect_entries(Path(args.results)), results_rel=args.results)
    if args.print:
        print(table)
        return 0
    readme = Path(args.readme)
    if args.check:
        if readme_in_sync(readme, table):
            print(f"{readme} leaderboard is up to date")
            return 0
        _eprint(f"{readme} leaderboard is out of date; run `anli-bench leaderboard`")
        return 1
    changed = update_readme(readme, table)
    print(f"{readme}: {'updated' if changed else 'already up to date'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="anli-bench", description="Benchmark LLMs on Adversarial NLI.")
    p.add_argument("--version", action="version", version=f"anli-bench {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def data_arg(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--data-dir",
            default=str(default_data_dir()),
            help="where ANLI is stored (default: data)",
        )

    sp = sub.add_parser("download", help="download and verify ANLI v1.0")
    data_arg(sp)
    sp.add_argument("--force", action="store_true", help="download again even if present")
    sp.set_defaults(func=cmd_download)

    sp = sub.add_parser("backends", help="list model backends and their options")
    sp.set_defaults(func=cmd_backends)

    def settings_args(sp: argparse.ArgumentParser) -> None:
        data_arg(sp)
        sp.add_argument("--model", default=DEFAULT_MODEL)
        sp.add_argument(
            "--backend",
            help="model backend (see `anli-bench backends`); default: anthropic for claude-* "
            "models, otherwise openai",
        )
        sp.add_argument(
            "--opt",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="backend option, repeatable (e.g. base_url=http://localhost:8000/v1)",
        )
        sp.add_argument("--rounds", nargs="+", choices=ROUNDS, default=list(ROUNDS))
        sp.add_argument("--prompt", choices=sorted(PROMPTS), default=DEFAULT_PROMPT)
        sp.add_argument("--effort", help="reasoning effort; values depend on the backend")
        sp.add_argument(
            "--shots", type=int, default=0, help="few-shot examples from the train split"
        )
        sp.add_argument(
            "--freeform",
            action="store_true",
            help="do not request JSON output; parse the label from free text",
        )
        sp.add_argument("--max-tokens", type=int, default=16000, help="cap on reasoning + answer")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument(
            "--runs-root", default="runs", help="where runs live (pilots are found here)"
        )

    sp = sub.add_parser("run", help="evaluate a model (resumable)")
    settings_args(sp)
    sp.add_argument("--split", choices=("dev", "test"), default="dev")
    sp.add_argument("--limit", type=int, help="items per round (seeded sample) for pilot runs")
    sp.add_argument(
        "--mode",
        choices=("auto", "online", "batch"),
        default="auto",
        help="auto (default): the batch API, at half price, for runs of more than 300 "
        "requests when the backend has one; online otherwise",
    )
    sp.add_argument("--concurrency", type=int, default=8, help="parallel requests (online mode)")
    sp.add_argument("--run-dir", help="default: runs/<model>_<split>_<settings>")
    sp.add_argument(
        "--max-cost",
        type=float,
        metavar="USD",
        help="refuse a run estimated above this many dollars; online runs also stop sending "
        "once their spend reaches it",
    )
    sp.add_argument("--dry-run", action="store_true", help="show what would be sent, send nothing")
    sp.add_argument("-y", "--yes", action="store_true", help="do not ask before large runs")
    sp.add_argument("--no-wait", action="store_true", help="batch mode: submit and exit")
    sp.add_argument("--poll", type=float, default=30.0, help="batch polling interval (s)")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser(
        "estimate", help="estimate the cost of pilot, dev and test runs (sends no model requests)"
    )
    settings_args(sp)
    sp.add_argument(
        "--output-tokens",
        type=int,
        action="append",
        metavar="N",
        help="assumed output tokens per item, repeatable (default: 500 1000 2000 4000, or "
        "the value measured by a pilot)",
    )
    sp.add_argument(
        "--count-sample",
        type=int,
        default=30,
        metavar="N",
        help="items whose input tokens are counted with the provider's free counting "
        "endpoint, when it has one (0: approximate from characters, no network)",
    )
    sp.add_argument("--out", help="also write the estimate to this file")
    sp.set_defaults(func=cmd_estimate)

    sp = sub.add_parser("collect", help="fetch results of submitted batches")
    data_arg(sp)
    sp.add_argument("run_dir")
    sp.add_argument("--wait", action="store_true", help="poll until all batches end")
    sp.add_argument("--poll", type=float, default=30.0)
    sp.set_defaults(func=cmd_collect)

    sp = sub.add_parser("score", help="recompute summary.json and summary.md for a run")
    sp.add_argument("run_dir")
    sp.set_defaults(func=cmd_score)

    sp = sub.add_parser("compare", help="compare runs side by side (paired McNemar test)")
    sp.add_argument("run_dirs", nargs="+")
    sp.add_argument("--out", help="also write the table to this file")
    sp.add_argument(
        "--think-budget",
        type=float,
        metavar="SECONDS",
        help="add a column: share of items whose thinking time is within this many seconds",
    )
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser(
        "human", help="label items yourself, timed, for a human baseline (interactive)"
    )
    data_arg(sp)
    sp.add_argument("--name", default="me", help="label for your results (default: me)")
    sp.add_argument("--split", choices=("dev", "test"), default="dev")
    sp.add_argument("--rounds", nargs="+", choices=ROUNDS, default=list(ROUNDS))
    sp.add_argument(
        "--limit",
        type=int,
        default=5,
        help="items per round (default 5). With the same --limit and --seed as a model "
        "pilot, the items are the same, so the comparison is paired",
    )
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--run-dir", help="default: runs/human-<name>_<split>_seed-<seed>")
    sp.add_argument("--runs-root", default="runs")
    sp.set_defaults(func=cmd_human)

    sp = sub.add_parser("export", help="copy a run into a leaderboard entry under results/")
    sp.add_argument("run_dir")
    sp.add_argument("entry_dir", help="e.g. results/claude-fable-5-2_effort-high_zero-shot")
    sp.add_argument("--name", help='display name, e.g. "Claude Fable 5.2"')
    sp.add_argument("--provider", help="e.g. Anthropic, OpenAI, Meta (self-hosted)")
    sp.add_argument("--submitted-by", dest="submitted_by", help="your GitHub handle")
    sp.add_argument("--parameters", help="parameter count if public, else 'undisclosed'")
    sp.add_argument("--notes", help="anything a reader should know about this entry")
    sp.set_defaults(func=cmd_export)

    sp = sub.add_parser("validate", help="check leaderboard entries against the official labels")
    data_arg(sp)
    sp.add_argument("entries", nargs="*", help="entry directories (default: all in --results)")
    sp.add_argument("--results", default="results")
    sp.set_defaults(func=cmd_validate)

    sp = sub.add_parser("leaderboard", help="write the leaderboard table into README.md")
    sp.add_argument("--results", default="results")
    sp.add_argument("--readme", default="README.md")
    sp.add_argument("--check", action="store_true", help="fail if README.md is out of date")
    sp.add_argument("--print", action="store_true", help="print the table instead")
    sp.set_defaults(func=cmd_leaderboard)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except FatalBackendError as e:
        _eprint(f"\nerror: {e}")
        return 2
    except ValueError as e:  # bad --opt / --effort for the chosen backend, etc.
        _eprint(f"error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
