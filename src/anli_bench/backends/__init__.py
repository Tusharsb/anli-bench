"""Backend registry.

Built-in backends are listed in ``_BUILTIN``. Third-party packages can add backends
without changing this repository by declaring an entry point::

    [project.entry-points."anli_bench.backends"]
    mybackend = "my_package.module:MyBackend"
"""

from __future__ import annotations

import importlib
from importlib.metadata import entry_points

from .base import (
    Backend,
    BackendError,
    BackendSettings,
    Completion,
    FatalBackendError,
    TransientBackendError,
)

__all__ = [
    "Backend",
    "BackendError",
    "BackendSettings",
    "Completion",
    "FatalBackendError",
    "TransientBackendError",
    "available_backends",
    "get_backend_class",
    "infer_backend",
]

_BUILTIN = {
    "anthropic": "anli_bench.backends.anthropic_backend:AnthropicBackend",
    "openai": "anli_bench.backends.openai_compat:OpenAICompatBackend",
}


def _load(target: str) -> type[Backend]:
    module, _, attr = target.partition(":")
    return getattr(importlib.import_module(module), attr)


def available_backends() -> dict[str, str]:
    found = dict(_BUILTIN)
    for ep in entry_points(group="anli_bench.backends"):
        found.setdefault(ep.name, ep.value)
    return found


def get_backend_class(name: str) -> type[Backend]:
    targets = available_backends()
    if name not in targets:
        raise ValueError(f"unknown backend {name!r}; available: {sorted(targets)}")
    cls = _load(targets[name])
    if not (isinstance(cls, type) and issubclass(cls, Backend)):
        raise TypeError(f"{targets[name]} is not a Backend subclass")
    return cls


def infer_backend(model: str) -> str:
    """Pick a backend from the model name when ``--backend`` is not given."""
    return "anthropic" if model.startswith("claude") else "openai"
