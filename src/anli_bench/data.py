"""Download and load the official ANLI v1.0 release.

The release is a zip of JSONL files, one per round and split:
``anli_v1.0/R{1,2,3}/{train,dev,test}.jsonl``. Each line has the fields
``uid``, ``context`` (the premise), ``hypothesis``, ``label`` (``e``/``n``/``c``),
``reason``, ``genre``, ``model_label``, ``emturk`` and ``tag``.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import urllib.request
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

ANLI_URL = "https://dl.fbaipublicfiles.com/anli/anli_v1.0.zip"
ANLI_SHA256 = "e5c058f2bb4e6190b0651badca2c590e45db95248f8b28cde674615ee40820bf"
ANLI_DIRNAME = "anli_v1.0"

ROUNDS: tuple[str, ...] = ("r1", "r2", "r3")
SPLITS: tuple[str, ...] = ("train", "dev", "test")
LABELS: tuple[str, ...] = ("entailment", "neutral", "contradiction")
SHORT_TO_LABEL = {"e": "entailment", "n": "neutral", "c": "contradiction"}

# Official split sizes, used to check that a download is complete.
EXPECTED_SIZES = {
    ("r1", "dev"): 1000,
    ("r1", "test"): 1000,
    ("r2", "dev"): 1000,
    ("r2", "test"): 1000,
    ("r3", "dev"): 1200,
    ("r3", "test"): 1200,
}


@dataclass(frozen=True)
class Example:
    uid: str
    round: str
    split: str
    premise: str
    hypothesis: str
    label: str
    genre: str | None = None
    reason: str | None = None


def default_data_dir() -> Path:
    return Path(os.environ.get("ANLI_DATA_DIR", "data"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract(zip_path: Path, dest: Path) -> None:
    """Extract only regular files under ``anli_v1.0/``, refusing any path that escapes ``dest``."""
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            name = member.filename
            if member.is_dir() or not name.startswith(f"{ANLI_DIRNAME}/"):
                continue
            target = (dest / name).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"unsafe path in archive: {name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)


def download(
    data_dir: Path | None = None,
    *,
    url: str = ANLI_URL,
    sha256: str | None = ANLI_SHA256,
    force: bool = False,
) -> Path:
    """Download and extract ANLI v1.0. Returns the extracted ``anli_v1.0`` directory."""
    data_dir = Path(data_dir or default_data_dir())
    root = data_dir / ANLI_DIRNAME
    if root.is_dir() and not force:
        return root
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / f"{ANLI_DIRNAME}.zip"
    if force or not zip_path.exists():
        tmp = zip_path.with_suffix(".zip.part")
        req = urllib.request.Request(url, headers={"User-Agent": "anli-bench"})
        with urllib.request.urlopen(req) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.replace(zip_path)
    if sha256 is not None:
        actual = _sha256(zip_path)
        if actual != sha256:
            zip_path.unlink()
            raise ValueError(f"checksum mismatch for {zip_path}: expected {sha256}, got {actual}")
    _safe_extract(zip_path, data_dir)
    return root


def _split_path(data_dir: Path, round_: str, split: str) -> Path:
    return Path(data_dir) / ANLI_DIRNAME / round_.upper() / f"{split}.jsonl"


def load_split(round_: str, split: str, data_dir: Path | None = None) -> list[Example]:
    round_ = round_.lower()
    if round_ not in ROUNDS:
        raise ValueError(f"unknown round {round_!r}; expected one of {ROUNDS}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    path = _split_path(Path(data_dir or default_data_dir()), round_, split)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `anli-bench download` first")
    examples = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            examples.append(
                Example(
                    uid=row["uid"],
                    round=round_,
                    split=split,
                    premise=row["context"],
                    hypothesis=row["hypothesis"],
                    label=SHORT_TO_LABEL[row["label"]],
                    genre=row.get("genre"),
                    reason=row.get("reason"),
                )
            )
    expected = EXPECTED_SIZES.get((round_, split))
    if expected is not None and len(examples) != expected:
        raise ValueError(f"{path} has {len(examples)} examples, expected {expected}")
    return examples


def load(
    rounds: Iterable[str] = ROUNDS, split: str = "test", data_dir: Path | None = None
) -> list[Example]:
    out: list[Example] = []
    for r in rounds:
        out.extend(load_split(r, split, data_dir))
    return out


def subsample(examples: Sequence[Example], limit: int | None, seed: int = 0) -> list[Example]:
    """Take up to ``limit`` examples per round with a seeded shuffle.

    For a fixed seed, the sample for a larger limit is a superset of the sample for a
    smaller one, so a pilot run can be extended later without re-querying examples.
    Original order is kept within the sample.
    """
    if limit is None:
        return list(examples)
    by_round: dict[str, list[int]] = {}
    for i, ex in enumerate(examples):
        by_round.setdefault(ex.round, []).append(i)
    keep: set[int] = set()
    for r, idxs in by_round.items():
        rng = random.Random(f"{seed}:{r}")
        shuffled = idxs[:]
        rng.shuffle(shuffled)
        keep.update(shuffled[:limit])
    return [ex for i, ex in enumerate(examples) if i in keep]
