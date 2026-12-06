"""Run configuration."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from .backends import BackendSettings, infer_backend
from .data import ROUNDS, SPLITS
from .prompts import DEFAULT_PROMPT

DEFAULT_MODEL = "claude-fable-5-2"

# Fields that change what the model is asked or how answers are produced. A run directory
# is bound to these values: resuming with different values is refused so one predictions
# file never mixes two setups. Rounds and limit may change between invocations (a pilot on
# 50 items per round can be extended to the full split).
IDENTITY_FIELDS = (
    "backend",
    "model",
    "split",
    "prompt",
    "effort",
    "shots",
    "structured",
    "max_tokens",
    "seed",
)


@dataclass
class RunConfig:
    model: str = DEFAULT_MODEL
    backend: str = ""  # empty: inferred from the model name
    split: str = "dev"
    rounds: tuple[str, ...] = field(default=ROUNDS)
    prompt: str = DEFAULT_PROMPT
    effort: str | None = None  # None: the backend's default_effort
    shots: int = 0
    structured: bool = True
    max_tokens: int = 16000
    options: dict[str, Any] = field(default_factory=dict)  # backend-specific (--opt k=v)
    limit: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        self.backend = self.backend or infer_backend(self.model)
        self.rounds = tuple(r.lower() for r in self.rounds)
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if self.shots < 0:
            raise ValueError("shots must be >= 0")

    def settings(self) -> BackendSettings:
        return BackendSettings(
            model=self.model,
            max_tokens=self.max_tokens,
            effort=self.effort,
            structured=self.structured,
            options=dict(self.options),
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rounds"] = list(self.rounds)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> RunConfig:
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in known}
        if "rounds" in kw:
            kw["rounds"] = tuple(kw["rounds"])
        return cls(**kw)

    def identity(self, non_identity_options: frozenset[str] = frozenset()) -> dict:
        d = self.to_dict()
        ident = {k: d[k] for k in IDENTITY_FIELDS}
        ident["options"] = {
            k: v for k, v in sorted(self.options.items()) if k not in non_identity_options
        }
        return ident

    def default_run_name(self, non_identity_options: frozenset[str] = frozenset()) -> str:
        parts = [
            re.sub(r"[^A-Za-z0-9._-]+", "-", self.model),
            self.split,
            f"prompt-{self.prompt}",
            f"effort-{self.effort or 'default'}",
            f"shots-{self.shots}",
        ]
        if self.seed:
            parts.append(f"seed-{self.seed}")
        if not self.structured:
            parts.append("freeform")
        for k, v in sorted(self.options.items()):
            if k not in non_identity_options and v not in (None, False):
                parts.append(re.sub(r"[^A-Za-z0-9._-]+", "-", f"{k}-{v}"))
        return "_".join(parts)


def parse_option(text: str) -> tuple[str, Any]:
    """Parse ``key=value`` from ``--opt``; true/false/none/integers are converted."""
    key, sep, raw = text.partition("=")
    if not sep or not key:
        raise ValueError(f"--opt expects key=value, got {text!r}")
    low = raw.lower()
    if low in ("true", "false"):
        return key, low == "true"
    if low in ("none", "null", ""):
        return key, None
    try:
        return key, int(raw)
    except ValueError:
        return key, raw
