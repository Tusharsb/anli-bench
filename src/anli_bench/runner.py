"""Run an evaluation, online (concurrent requests) or through a backend's batch API.

A run lives in one directory:

- ``config.json``       the run configuration and tool versions
- ``prompts.json``      the exact system prompt sent for each round
- ``predictions.jsonl`` one record per request, appended as results arrive
- ``batches.json``      submitted batch ids (batch mode only)

Runs are resumable: items that already have a successful record are skipped, and items
whose last record is an API error are tried again.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .backends import (
    Backend,
    BackendError,
    FatalBackendError,
    TransientBackendError,
    get_backend_class,
)
from .config import RunConfig
from .data import Example, load_split
from .estimate import AUTO_BATCH_ABOVE
from .pricing import record_cost
from .prompts import build_system_prompt, render_item, select_shots
from .records import error_record, record_from_completion

CONFIG_FILE = "config.json"
PROMPTS_FILE = "prompts.json"
PREDICTIONS_FILE = "predictions.jsonl"
BATCHES_FILE = "batches.json"

_CUSTOM_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class ConfigMismatchError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_json(path: Path, default: Any) -> Any:
    return json.loads(path.read_text()) if path.exists() else default


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def resolve_config(cfg: RunConfig) -> RunConfig:
    """Fill in backend defaults (effort) so the stored config says exactly what was sent."""
    cls = get_backend_class(cfg.backend)
    if cfg.effort is None and cls.default_effort is not None:
        cfg = dataclasses.replace(cfg, effort=cls.default_effort)
    return cfg


def make_backend(cfg: RunConfig, client: Any = None) -> Backend:
    return get_backend_class(cfg.backend)(cfg.settings(), client)


def load_config(run_dir: Path) -> RunConfig:
    meta = _read_json(Path(run_dir) / CONFIG_FILE, None)
    if meta is None:
        raise FileNotFoundError(f"{run_dir}/{CONFIG_FILE} not found")
    return RunConfig.from_dict(meta["config"])


def prepare_run_dir(run_dir: Path, cfg: RunConfig) -> None:
    """Create the run directory, or check that an existing one used the same setup."""
    non_ident = get_backend_class(cfg.backend).non_identity_options
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / CONFIG_FILE
    meta = _read_json(path, None)
    if meta is not None:
        old = RunConfig.from_dict(meta["config"])
        a, b = old.identity(non_ident), cfg.identity(non_ident)
        if a != b:
            diff = {k: (a.get(k), b.get(k)) for k in b if a.get(k) != b.get(k)}
            raise ConfigMismatchError(
                f"{run_dir} was created with a different setup {diff} (old, new). "
                "Use another --run-dir."
            )
        rounds = sorted(set(old.rounds) | set(cfg.rounds))
        limit = None if old.limit is None or cfg.limit is None else max(old.limit, cfg.limit)
        merged = dataclasses.replace(cfg, rounds=tuple(rounds), limit=limit)
        created = meta.get("created_at", _now())
    else:
        merged, created = cfg, _now()
    stored = merged.to_dict()
    stored["options"] = {k: v for k, v in merged.options.items() if k != "api_key"}
    _write_json(
        path,
        {
            "config": stored,
            "anli_bench_version": __version__,
            "python_version": sys.version.split()[0],
            "created_at": created,
            "updated_at": _now(),
        },
    )


def build_system_prompts(cfg: RunConfig, data_dir: Path | None = None) -> dict[str, str]:
    """System prompt per round. Few-shot examples come from that round's train split."""
    systems = {}
    for r in cfg.rounds:
        shots = (
            select_shots(load_split(r, "train", data_dir), cfg.shots, cfg.seed) if cfg.shots else []
        )
        systems[r] = build_system_prompt(cfg.prompt, shots, cfg.structured)
    return systems


def save_prompts(run_dir: Path, systems: dict[str, str]) -> None:
    path = run_dir / PROMPTS_FILE
    saved = _read_json(path, {})
    for r, text in systems.items():
        if r in saved and saved[r] != text:
            raise ConfigMismatchError(
                f"system prompt for {r} differs from the one stored in {path}; "
                "use another --run-dir"
            )
        saved[r] = text
    _write_json(path, saved)


def load_records(run_dir: Path) -> dict[str, dict]:
    """Latest record per uid."""
    path = Path(run_dir) / PREDICTIONS_FILE
    records: dict[str, dict] = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    records[rec["uid"]] = rec
    return records


def pending(examples: Iterable[Example], records: dict[str, dict]) -> list[Example]:
    return [ex for ex in examples if ex.uid not in records or records[ex.uid].get("error")]


class Progress:
    """Single-line progress report on stderr."""

    def __init__(
        self, total: int, model: str, batch: bool = False, stream=None, every: float = 2.0
    ):
        self.total, self.model, self.batch = total, model, batch
        self.stream = stream or sys.stderr
        self.every = every
        self.done = self.correct = self.errors = 0
        self.cost = 0.0
        self._last = 0.0

    def __call__(self, rec: dict) -> None:
        self.done += 1
        if rec.get("error"):
            self.errors += 1
        else:
            self.correct += bool(rec.get("correct"))
            model = rec.get("served_by") or self.model
            self.cost += record_cost(model, rec.get("usage"), self.batch) or 0.0
        now = time.monotonic()
        if now - self._last >= self.every or self.done == self.total:
            self._last = now
            scored = self.done - self.errors
            acc = self.correct / scored if scored else 0.0
            self.stream.write(
                f"\r{self.done}/{self.total} done  acc={acc:.3f}  errors={self.errors}  "
                f"est. cost=${self.cost:.2f}   "
            )
            if self.done == self.total:
                self.stream.write("\n")
            self.stream.flush()


class SpendCap:
    """Stops an online run once its estimated spend reaches ``limit_usd``.

    Requests already in flight when the cap is reached still complete, so the run can end
    slightly above the cap (at most ``concurrency`` requests).
    """

    def __init__(self, limit_usd: float, model: str):
        self.limit, self.model, self.spent = limit_usd, model, 0.0

    @property
    def reached(self) -> bool:
        return self.spent >= self.limit

    def add(self, rec: dict) -> bool:
        """Count one record's cost; return True once the cap is reached."""
        if not rec.get("error"):
            model = rec.get("served_by") or self.model
            batch = rec.get("mode") == "batch"
            self.spent += record_cost(model, rec.get("usage"), batch) or 0.0
        return self.reached


def choose_mode(requested: str, backend: Backend, n_todo: int, run_dir: Path) -> str:
    """Resolve ``--mode auto``: the batch API (half price) for large runs, if available.

    A run with batches still in flight stays in batch mode, so that their items are
    collected rather than sent a second time.
    """
    if requested != "auto":
        return requested
    if not backend.supports_batch:
        return "online"
    return "batch" if n_todo > AUTO_BATCH_ABOVE or _in_flight(run_dir) else "online"


async def run_online(
    examples: Sequence[Example],
    cfg: RunConfig,
    systems: dict[str, str],
    run_dir: Path,
    backend: Backend,
    *,
    concurrency: int = 8,
    on_record: Callable[[dict], None] | None = None,
    spend_cap: SpendCap | None = None,
) -> dict[str, dict]:
    """Send one request per pending item, ``concurrency`` at a time."""
    todo = pending(examples, load_records(run_dir))
    sem = asyncio.Semaphore(concurrency)
    abort = asyncio.Event()
    fatal: list[FatalBackendError] = []

    with (Path(run_dir) / PREDICTIONS_FILE).open("a", encoding="utf-8") as out:

        async def one(ex: Example) -> None:
            async with sem:
                if abort.is_set():
                    return
                t0 = time.monotonic()
                try:
                    comp = await backend.generate(
                        systems[ex.round],
                        render_item(ex.premise, ex.hypothesis),
                        cache_system=cfg.shots > 0,
                    )
                    rec = record_from_completion(
                        ex,
                        comp,
                        requested_model=cfg.model,
                        mode="online",
                        latency_s=time.monotonic() - t0,
                    )
                except FatalBackendError as e:
                    abort.set()
                    fatal.append(e)
                    return
                except TransientBackendError as e:
                    rec = error_record(ex, str(e), mode="online", status_code=e.status_code)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                if on_record:
                    on_record(rec)
                if spend_cap is not None and spend_cap.add(rec):
                    abort.set()  # send nothing more; requests in flight still finish

        try:
            await asyncio.gather(*(one(ex) for ex in todo))
        finally:
            await backend.aclose()

    if fatal:
        raise fatal[0]
    return load_records(run_dir)


def _in_flight(run_dir: Path) -> set[str]:
    state = _read_json(Path(run_dir) / BATCHES_FILE, [])
    return {uid for b in state if not b.get("collected") for uid in b["uids"]}


def submit_batch(
    examples: Sequence[Example],
    cfg: RunConfig,
    systems: dict[str, str],
    run_dir: Path,
    backend: Backend,
) -> str | None:
    """Submit pending items that are not already in an uncollected batch. Returns the batch id."""
    if not backend.supports_batch:
        raise ValueError(f"backend {backend.name!r} has no batch mode; use --mode online")
    busy = _in_flight(run_dir)
    todo = [ex for ex in pending(examples, load_records(run_dir)) if ex.uid not in busy]
    if not todo:
        return None
    requests = []
    for ex in todo:
        if not _CUSTOM_ID_RE.match(ex.uid):
            raise ValueError(f"uid {ex.uid!r} is not a valid batch custom_id")
        payload = backend.request_payload(
            systems[ex.round], render_item(ex.premise, ex.hypothesis), cache_system=cfg.shots > 0
        )
        requests.append((ex.uid, payload))
    batch_id = backend.submit_batch(requests)
    path = Path(run_dir) / BATCHES_FILE
    state = _read_json(path, [])
    state.append(
        {
            "id": batch_id,
            "submitted_at": _now(),
            "uids": [ex.uid for ex in todo],
            "collected": False,
        }
    )
    _write_json(path, state)
    return batch_id


def collect_batches(
    examples_by_uid: dict[str, Example],
    cfg: RunConfig,
    run_dir: Path,
    backend: Backend,
    *,
    wait: bool = True,
    poll_s: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
    on_status: Callable[[str, str], None] | None = None,
    on_record: Callable[[dict], None] | None = None,
) -> bool:
    """Write results of ended batches. Returns True when every submitted batch is collected."""
    path = Path(run_dir) / BATCHES_FILE
    state = _read_json(path, [])
    for entry in state:
        if entry.get("collected"):
            continue
        while True:
            ended, status = backend.batch_status(entry["id"])
            if ended:
                break
            if on_status:
                on_status(entry["id"], status)
            if not wait:
                return False
            sleep(poll_s)
        with (Path(run_dir) / PREDICTIONS_FILE).open("a", encoding="utf-8") as out:
            for custom_id, result in backend.batch_results(entry["id"]):
                ex = examples_by_uid.get(custom_id)
                if ex is None:
                    continue
                if isinstance(result, BackendError):
                    rec = error_record(ex, str(result), mode="batch")
                else:
                    rec = record_from_completion(
                        ex, result, requested_model=cfg.model, mode="batch"
                    )
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if on_record:
                    on_record(rec)
        entry["collected"] = True
        entry["collected_at"] = _now()
        _write_json(path, state)
    return True
