"""The interface every model backend implements.

A backend turns one ANLI item (a system prompt and a user message) into a
:class:`Completion`. Everything else - data, prompts, scoring, reports, the leaderboard -
is shared. To add a provider, subclass :class:`Backend` and register it (see
``docs/ADDING_A_BACKEND.md``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, ClassVar


@dataclass
class Completion:
    """A provider-neutral model response."""

    text: str
    # Normalized: "end", "max_tokens", "refusal", or a provider-specific value.
    stop_reason: str | None = "end"
    model: str | None = None  # the model that actually answered, if the provider reports it
    usage: dict[str, int] = field(default_factory=dict)  # input/output/cache token counts
    request_id: str | None = None
    refusal_category: str | None = None
    fell_back: bool = False  # answered by a different model than requested
    thinking_summary: str | None = None


class BackendError(Exception):
    """Base class for errors raised by backends."""


class FatalBackendError(BackendError):
    """Every request would fail the same way (bad credentials, unknown model, bad parameter).

    The run stops instead of sending the rest of the split.
    """


class TransientBackendError(BackendError):
    """This request failed but a retry may work (rate limit after retries, server error).

    The item is recorded as an API error and retried on the next invocation.
    """

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class BackendSettings:
    """The generic run settings a backend needs."""

    model: str
    max_tokens: int = 16000
    effort: str | None = None  # reasoning effort; each backend maps it to its own parameter
    structured: bool = True  # ask for JSON {"label": ...} via the provider's schema feature
    options: dict[str, Any] = field(default_factory=dict)  # backend-specific, from --opt k=v


class Backend(ABC):
    #: Registry name, used with ``--backend``.
    name: ClassVar[str]
    #: Options this backend accepts in ``--opt key=value``. Values here are defaults.
    option_defaults: ClassVar[dict[str, Any]] = {}
    #: Options that do not change model outputs (endpoints, secrets) and so do not bind a
    #: run directory to them.
    non_identity_options: ClassVar[frozenset[str]] = frozenset()
    #: Effort used when the user does not pass ``--effort`` (None: provider default).
    default_effort: ClassVar[str | None] = None
    #: Accepted ``--effort`` values (empty: the backend ignores effort).
    effort_levels: ClassVar[tuple[str, ...]] = ()
    supports_batch: ClassVar[bool] = False

    def __init__(self, settings: BackendSettings, client: Any = None):
        unknown = set(settings.options) - set(self.option_defaults)
        if unknown:
            raise ValueError(
                f"backend {self.name!r} does not accept options {sorted(unknown)}; "
                f"known: {sorted(self.option_defaults)}"
            )
        if settings.effort is not None and settings.effort not in self.effort_levels:
            raise ValueError(
                f"backend {self.name!r} accepts --effort in {self.effort_levels or '(none)'}"
            )
        self.settings = settings
        self.options = {**self.option_defaults, **settings.options}
        self._client = client

    # ---- online -------------------------------------------------------------------------

    @abstractmethod
    def request_payload(self, system: str, user: str, *, cache_system: bool) -> dict[str, Any]:
        """The provider request body for one item (shown by ``--dry-run``)."""

    @abstractmethod
    async def generate(self, system: str, user: str, *, cache_system: bool) -> Completion:
        """Send one request. Raise FatalBackendError or TransientBackendError on failure."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release clients. Called once at the end of an online run."""

    # ---- cost estimates (optional) ------------------------------------------------------

    def count_tokens(self, system: str, user: str, *, cache_system: bool) -> int:
        """Input tokens of one request, counted by the provider without running the model.

        Used by ``anli-bench estimate``. Backends without a free counting endpoint leave
        this unimplemented, and the estimate falls back to a character-based approximation.
        """
        raise NotImplementedError

    # ---- batch (optional) ---------------------------------------------------------------

    def submit_batch(self, requests: list[tuple[str, dict[str, Any]]]) -> str:
        """Submit (custom_id, payload) pairs; return a batch id."""
        raise NotImplementedError(f"backend {self.name!r} has no batch mode")

    def batch_status(self, batch_id: str) -> tuple[bool, str]:
        """Return (ended, human-readable status)."""
        raise NotImplementedError

    def batch_results(self, batch_id: str) -> Iterator[tuple[str, Completion | BackendError]]:
        """Yield (custom_id, Completion or the error for that item)."""
        raise NotImplementedError
