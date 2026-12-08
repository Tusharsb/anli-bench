"""Human baseline: label ANLI items yourself, one at a time, timed.

Each item is timed in two parts, so reading and reasoning can be told apart:

1. The premise and the statement are shown. Press Enter once you have read both
   (``read_s``).
2. Answer ``e``, ``n`` or ``c``. The time from Enter to the answer is the reasoning time
   (``decide_s``), the human counterpart of a model's thinking time.

Answers are saved after every item in an ordinary run directory, so a session can be
stopped and resumed, scored with ``anli-bench score`` and compared with model runs with
``anli-bench compare``. With the same ``--limit`` and ``--seed`` a human session covers
exactly the items of a model pilot, so the comparison is paired.
"""

from __future__ import annotations

import json
import shutil
import sys
import textwrap
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .config import RunConfig
from .data import Example
from .metrics import ROUND_NAMES
from .records import base_record
from .runner import CONFIG_FILE, PREDICTIONS_FILE, load_records, pending

KEYS = {"e": "entailment", "n": "neutral", "c": "contradiction"}
_clock = time.monotonic  # replaced in tests

INTRO = """\
You will see a premise (a short passage) and a statement. Label the statement:

  e  entailment     definitely correct given the premise
  n  neutral        neither definitely correct nor definitely incorrect
  c  contradiction  definitely incorrect given the premise

Use common sense and world knowledge, but do not assume facts the premise does not
support. These are the definitions the models get.

For each item: read the premise and the statement, press Enter, then type your label.
Reading time and reasoning time (Enter to answer) are measured separately. Your answers
are saved as you go; type q to stop, and run the same command later to continue."""


class HumanRunMismatchError(ValueError):
    pass


def human_config(name: str, split: str, rounds: Sequence[str], limit: int | None, seed: int):
    return RunConfig(
        model=f"human:{name}",
        backend="human",
        split=split,
        rounds=tuple(rounds),
        prompt="v1",
        effort=None,
        limit=limit,
        seed=seed,
    )


def default_run_name(cfg: RunConfig) -> str:
    name = cfg.model.split(":", 1)[1]
    safe = "".join(c if c.isalnum() or c in "._-" else "-" for c in name)
    return f"human-{safe}_{cfg.split}_seed-{cfg.seed}"


def prepare_human_dir(run_dir: Path, cfg: RunConfig) -> None:
    """Create the run directory, or check that an existing one is the same person and split."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / CONFIG_FILE
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if path.exists():
        meta = json.loads(path.read_text())
        old = RunConfig.from_dict(meta["config"])
        for field in ("model", "backend", "split", "seed"):
            if getattr(old, field) != getattr(cfg, field):
                raise HumanRunMismatchError(
                    f"{run_dir} holds a different session ({field}: {getattr(old, field)!r}); "
                    "use another --run-dir"
                )
        rounds = tuple(sorted(set(old.rounds) | set(cfg.rounds)))
        limit = None if old.limit is None or cfg.limit is None else max(old.limit, cfg.limit)
        cfg = RunConfig.from_dict({**cfg.to_dict(), "rounds": rounds, "limit": limit})
        created = meta.get("created_at", now)
    else:
        created = now
    record = {
        "config": cfg.to_dict(),
        "anli_bench_version": __version__,
        "created_at": created,
        "updated_at": now,
    }
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def _wrap(text: str, width: int) -> str:
    paras = text.replace("<br>", "\n").splitlines()
    return "\n".join(
        textwrap.fill(p, width, initial_indent="  ", subsequent_indent="  ") for p in paras
    )


def run_session(
    examples: Sequence[Example],
    run_dir: Path,
    *,
    name: str,
    ask: Callable[[str], str] | None = None,
    say: Callable[[str], None] = print,
    width: int | None = None,
) -> int:
    """Show pending items and record timed answers. Returns the number answered."""
    ask = ask or input
    width = width or min(88, shutil.get_terminal_size((88, 24)).columns) - 2
    todo = pending(examples, load_records(run_dir))
    if not todo:
        say("Every item of this session is already answered.")
        return 0
    say(INTRO)
    answered = 0
    with (run_dir / PREDICTIONS_FILE).open("a", encoding="utf-8") as out:
        for i, ex in enumerate(todo, 1):
            say("")
            say("─" * width)
            say(f"Item {i} of {len(todo)}  ({ROUND_NAMES.get(ex.round, ex.round)})")
            say("")
            say("PREMISE")
            say(_wrap(ex.premise, width))
            say("")
            say("STATEMENT")
            say(_wrap(ex.hypothesis, width))
            say("")
            try:
                t0 = _clock()
                if ask("Press Enter when you have read both (q to stop) ").strip().lower() == "q":
                    break
                t1 = _clock()
                answer = ""
                while answer not in KEYS:
                    answer = ask("Label [e/n/c] (q to stop): ").strip().lower()[:1]
                    if answer == "q":
                        break
                if answer == "q":
                    break
                t2 = _clock()
            except (EOFError, KeyboardInterrupt):
                say("")
                break
            pred = KEYS[answer]
            rec = base_record(ex)
            rec.update(
                {
                    "pred": pred,
                    "correct": pred == ex.label,
                    "stop_reason": "end",
                    "served_by": f"human:{name}",
                    "fell_back": False,
                    "usage": None,
                    "mode": "human",
                    "read_s": round(t1 - t0, 3),
                    "decide_s": round(t2 - t1, 3),
                    "latency_s": round(t2 - t0, 3),
                    "error": None,
                }
            )
            out.write(json.dumps(rec) + "\n")
            out.flush()
            answered += 1
    left = len(todo) - answered
    say(f"\n{answered} answered" + (f", {left} left for next time." if left else "."))
    return answered


def require_terminal() -> bool:
    return sys.stdin.isatty()
