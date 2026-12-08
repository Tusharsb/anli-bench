"""Cost estimates, made before money is spent.

Input tokens are counted with the provider's free counting endpoint where there is one, and
otherwise approximated from character counts. Output tokens cannot be known in advance: a
reasoning model spends most of them thinking, and how long it thinks depends on the model,
the effort level and the item. They come from a pilot run with the same settings when one
exists, and from assumed values otherwise.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .backends import Backend, BackendError, get_backend_class
from .config import RunConfig
from .data import EXPECTED_SIZES, Example
from .pricing import BATCH_DISCOUNT, PRICES, record_cost
from .prompts import render_item

CHARS_PER_TOKEN = 3.5  # rough figure for English text, used only when tokens cannot be counted
ASSUMED_OUTPUT_TOKENS = (500, 1000, 2000, 4000)
PILOT_LIMIT = 20  # items per round in the recommended pilot
SAMPLE_LIMIT = 100  # items per round in the recommended dev sample for choosing settings
AUTO_BATCH_ABOVE = 300  # `run --mode auto` uses the batch API above this many requests

_USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


@dataclass(frozen=True)
class TokenProfile:
    """Mean tokens per item, and where the numbers come from."""

    input_tokens: float
    output_tokens: float | None
    cache_creation_input_tokens: float = 0.0
    cache_read_input_tokens: float = 0.0
    n: int = 0
    source: str = ""

    def usage(self, output_tokens: float | None = None) -> dict[str, float]:
        out = self.output_tokens if output_tokens is None else output_tokens
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": out or 0.0,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
        }


def profile_from_records(records: Iterable[dict], source: str = "") -> TokenProfile | None:
    """Mean usage over the scored records of a run (API errors are skipped)."""
    ok = [r for r in records if not r.get("error") and r.get("usage")]
    if not ok:
        return None
    mean = {k: statistics.fmean(r["usage"].get(k, 0) for r in ok) for k in _USAGE_KEYS}
    return TokenProfile(**mean, n=len(ok), source=source)


def _setup(cfg: RunConfig) -> dict:
    """Settings that change what a request costs: identity without split and seed."""
    ident = cfg.identity(get_backend_class(cfg.backend).non_identity_options)
    ident.pop("split")
    ident.pop("seed")
    return ident


def find_pilot(
    runs_root: Path, cfg: RunConfig, extra_dirs: Sequence[Path] = ()
) -> TokenProfile | None:
    """Token usage measured by earlier runs with the same settings (any split or sample).

    Searches ``runs_root/*`` and ``extra_dirs``, and returns the run with the most scored
    items, or None.
    """
    from .runner import load_config, load_records  # runner imports nothing from here

    want = _setup(cfg)
    dirs = {p.parent.resolve() for p in Path(runs_root).glob("*/config.json")}
    dirs |= {Path(d).resolve() for d in extra_dirs if (Path(d) / "config.json").exists()}
    best: TokenProfile | None = None
    for d in sorted(dirs):
        try:
            other = load_config(d)
            if _setup(other) != want:
                continue
        except (OSError, ValueError, KeyError, TypeError):
            continue  # unreadable or foreign directory
        prof = profile_from_records(load_records(d).values(), source=_display(d))
        if prof and (best is None or prof.n > best.n):
            best = prof
    return best


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def measure_input(
    backend: Backend,
    systems: dict[str, str],
    examples: Sequence[Example],
    *,
    cache_system: bool,
    sample: int = 30,
    seed: int = 0,
) -> TokenProfile:
    """Mean input tokens per item over ``examples``.

    Counts a random sample with the backend's free counting endpoint and scales by
    character length to all examples. Without one (or with ``sample=0``, or if counting
    fails) it approximates from characters.
    """

    def chars(ex: Example) -> int:
        return len(systems[ex.round]) + len(render_item(ex.premise, ex.hypothesis))

    mean_chars = statistics.fmean(chars(ex) for ex in examples)
    approx = f"approximated as {CHARS_PER_TOKEN} characters per token"
    if sample <= 0:
        return TokenProfile(mean_chars / CHARS_PER_TOKEN, None, source=approx)
    picked = random.Random(seed).sample(list(examples), min(sample, len(examples)))
    try:
        counted = [
            backend.count_tokens(
                systems[ex.round],
                render_item(ex.premise, ex.hypothesis),
                cache_system=cache_system,
            )
            for ex in picked
        ]
    except NotImplementedError:
        return TokenProfile(mean_chars / CHARS_PER_TOKEN, None, source=approx)
    except BackendError as e:
        return TokenProfile(
            mean_chars / CHARS_PER_TOKEN, None, source=f"{approx} (counting failed: {e})"
        )
    ratio = sum(counted) / sum(chars(ex) for ex in picked)
    return TokenProfile(
        ratio * mean_chars,
        None,
        n=len(picked),
        source=f"counted by the API on {len(picked)} items, scaled to all {len(examples):,}",
    )


def item_cost(
    model: str, profile: TokenProfile, batch: bool, output_tokens: float | None = None
) -> float | None:
    return record_cost(model, profile.usage(output_tokens), batch)


def run_cost(
    cfg: RunConfig, n_items: int, batch: bool, profile: TokenProfile | None
) -> float | None:
    """Estimated cost of sending ``n_items`` requests, from a pilot's measured usage."""
    if profile is None or profile.output_tokens is None:
        return None
    per_item = item_cost(cfg.model, profile, batch)
    return None if per_item is None else per_item * n_items


@dataclass(frozen=True)
class _Stage:
    label: str
    items: int
    batch: bool


def _stages(cfg: RunConfig, batch_ok: bool) -> list[_Stage]:
    def full(split: str) -> int:
        return sum(EXPECTED_SIZES[(r, split)] for r in cfg.rounds)

    def stage(name: str, n: int) -> _Stage:
        batch = batch_ok and n > AUTO_BATCH_ABOVE
        return _Stage(f"{name}: {n:,}, {'batch' if batch else 'online'}", n, batch)

    k = len(cfg.rounds)
    return [
        stage(f"Pilot (`--limit {PILOT_LIMIT}`)", PILOT_LIMIT * k),
        stage(f"Dev sample (`--limit {SAMPLE_LIMIT}`)", SAMPLE_LIMIT * k),
        stage("Full dev", full("dev")),
        stage("Full test", full("test")),
    ]


def _usd(x: float | None) -> str:
    return "n/a" if x is None else f"${x:,.2f}"


def render_estimate(
    cfg: RunConfig,
    input_profile: TokenProfile,
    pilot: TokenProfile | None,
    assumed_output: Sequence[float],
    batch_ok: bool,
) -> str:
    price = PRICES.get(cfg.model)
    effort = f"effort {cfg.effort}" if cfg.effort else "provider default effort"
    shots = f"{cfg.shots}-shot" if cfg.shots else "zero-shot"
    lines = [
        f"# Cost estimate: `{cfg.model}`",
        "",
        f"Setup: {cfg.backend}, {effort}, {shots}, prompt {cfg.prompt}, "
        f"max_tokens {cfg.max_tokens:,}.",
        "",
        f"- **Input:** {input_profile.input_tokens:,.0f} tokens per item ({input_profile.source}).",
    ]
    if pilot is not None and pilot.output_tokens is not None:
        lines.append(
            f"- **Output:** {pilot.output_tokens:,.0f} tokens per item, measured over "
            f"{pilot.n:,} items in `{pilot.source}`."
        )
    else:
        lines.append(
            "- **Output:** unknown until a pilot with these settings has run; the rows below "
            "assume values. Reasoning models spend most of their output tokens thinking."
        )
    if price is None:
        lines += [
            "",
            f"No price is known for `{cfg.model}`; add it to `src/anli_bench/pricing.py` to "
            "get dollar estimates.",
        ]
        return "\n".join(lines) + "\n"
    discount = f", batch {int(BATCH_DISCOUNT * 100)}% of that" if batch_ok else ""
    lines += [
        f"- **Prices:** ${price.input:,.2f} input / ${price.output:,.2f} output per million "
        f"tokens{discount} (`pricing.py`; check current list prices).",
        "",
    ]

    stages = _stages(cfg, batch_ok)
    pilot_s, sample_s, dev_s, test_s = stages
    header = ["Output tokens per item", *(s.label for s in stages), "Lean plan", "Full plan"]
    lines += ["| " + " | ".join(header) + " |", "|" + "---:|" * len(header)]

    rows: list[tuple[str, float | None]] = []
    if pilot is not None and pilot.output_tokens is not None:
        rows.append((f"{pilot.output_tokens:,.0f} (measured)", None))
    rows += [(f"{t:,.0f} (assumed)", t) for t in assumed_output]
    profile = pilot if pilot is not None and pilot.output_tokens is not None else input_profile
    for label, out in rows:
        costs = {}
        for s in stages:
            per_item = item_cost(cfg.model, profile, s.batch, out)
            costs[s] = None if per_item is None else per_item * s.items
        lean = 2 * costs[sample_s] + costs[test_s]
        full = costs[pilot_s] + costs[dev_s] + costs[test_s]
        cells = [label, *(_usd(costs[s]) for s in stages), _usd(lean), _usd(full)]
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "- **Lean plan:** the dev sample at two effort levels (the pilot is part of the "
        "first, because samples are nested), then the full test split. An upper bound: a "
        "lower effort level usually produces fewer tokens. The leaderboard row has no dev "
        "numbers.",
        "- **Full plan:** pilot, full dev and full test, as in CONTRIBUTING.md.",
    ]
    if batch_ok:
        lines.append(
            f"- Runs over {AUTO_BATCH_ABOVE} requests use the batch API by default "
            "(`run --mode auto`)."
        )
    else:
        lines.append("- This backend has no batch API, so every run is priced online.")
    if pilot is None and cfg.shots:
        lines.append(
            "- Prompt caching is not counted, so these few-shot estimates are slightly high."
        )
    lines.append("- Actual spend is reported in each run's `summary.md`.")
    return "\n".join(lines) + "\n"
