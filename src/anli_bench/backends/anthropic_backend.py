"""Claude models through the official Anthropic Python SDK.

Options (``--opt key=value``):

- ``fallback=default``: server-side refusal fallback (beta). Off by default so that every
  scored answer comes from the requested model; when on, answers from the fallback model
  are flagged in the results.
- ``thinking_summary=true``: store a summary of the model's thinking with each prediction.
  Thinking is billed the same either way.

Credentials are resolved by the SDK: ``ant auth login`` or ``ANTHROPIC_API_KEY``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, ClassVar

import anthropic

from ..prompts import LABEL_SCHEMA
from .base import (
    Backend,
    BackendError,
    BackendSettings,
    Completion,
    FatalBackendError,
    TransientBackendError,
)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
AUTH_HINT = "Sign in with `ant auth login`, or set ANTHROPIC_API_KEY."

# Errors that will fail every request the same way. Examples: bad key, unknown model, an
# organization without the 30-day data retention Claude Fable requires.
_FATAL = (
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError,
    anthropic.BadRequestError,
)


@contextmanager
def _mapped_errors() -> Iterator[None]:
    """Turn SDK exceptions into FatalBackendError (stop the run) or TransientBackendError."""
    try:
        yield
    except _FATAL as e:
        hint = f" {AUTH_HINT}" if isinstance(e, anthropic.AuthenticationError) else ""
        raise FatalBackendError(f"{type(e).__name__}: {e.message}{hint}") from e
    except anthropic.APIStatusError as e:
        raise TransientBackendError(f"{type(e).__name__}: {e.message}", e.status_code) from e
    except anthropic.APIConnectionError as e:
        raise TransientBackendError(f"{type(e).__name__}: {e}") from e
    except TypeError as e:  # raised by the SDK when no credentials can be resolved
        if "resolve authentication" not in str(e):
            raise
        raise FatalBackendError(f"no Anthropic credentials found. {AUTH_HINT}") from e


def _usage(usage: Any) -> dict[str, int]:
    keys = (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    )
    return {k: int(getattr(usage, k, 0) or 0) for k in keys} if usage is not None else {}


class AnthropicBackend(Backend):
    name = "anthropic"
    option_defaults: ClassVar[dict[str, Any]] = {"fallback": None, "thinking_summary": False}
    default_effort = "high"
    effort_levels = ("low", "medium", "high", "xhigh", "max")
    supports_batch = True

    def __init__(self, settings: BackendSettings, client: Any = None):
        super().__init__(settings, client)
        if self.options["fallback"] not in (None, "default"):
            raise ValueError("anthropic option fallback must be 'default' or unset")

    # The async client serves online runs, the sync client serves batches; tests inject one.
    def _async_client(self) -> Any:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(max_retries=8)  # honours retry-after
        return self._client

    def _sync_client(self) -> Any:
        if self._client is None:
            self._client = anthropic.Anthropic(max_retries=8)
        return self._client

    def request_payload(self, system: str, user: str, *, cache_system: bool) -> dict[str, Any]:
        """Keyword arguments for ``messages.create`` (also valid as batch ``params``).

        ``thinking`` is omitted: on Claude Fable and Claude Opus 5.5 thinking is always on
        and ``output_config.effort`` sets its depth. ``temperature`` is not sent: current
        models reject it.
        """
        s = self.settings
        block: dict[str, Any] = {"type": "text", "text": system}
        if cache_system:
            block["cache_control"] = {"type": "ephemeral"}
        params: dict[str, Any] = {
            "model": s.model,
            "max_tokens": s.max_tokens,
            "system": [block],
            "messages": [{"role": "user", "content": user}],
        }
        output_config: dict[str, Any] = {}
        if s.effort:
            output_config["effort"] = s.effort
        if s.structured:
            output_config["format"] = {"type": "json_schema", "schema": LABEL_SCHEMA}
        if output_config:
            params["output_config"] = output_config
        if self.options["thinking_summary"]:
            params["thinking"] = {"type": "adaptive", "display": "summarized"}
        return params

    def to_completion(self, msg: Any) -> Completion:
        content = list(getattr(msg, "content", None) or [])
        text = "".join(getattr(b, "text", "") for b in content if getattr(b, "type", "") == "text")
        stop = getattr(msg, "stop_reason", None)
        category = None
        if stop == "refusal":
            details = getattr(msg, "stop_details", None)
            category = getattr(details, "category", None) if details else None
        served_by = getattr(msg, "model", None) or self.settings.model
        thinking = None
        if self.options["thinking_summary"]:
            parts = [
                getattr(b, "thinking", "")
                for b in content
                if getattr(b, "type", "") == "thinking" and getattr(b, "thinking", "")
            ]
            thinking = "\n\n".join(parts) or None
        return Completion(
            text=text,
            stop_reason={"end_turn": "end"}.get(stop, stop),
            model=served_by,
            usage=_usage(getattr(msg, "usage", None)),
            request_id=getattr(msg, "_request_id", None) or getattr(msg, "id", None),
            refusal_category=category,
            fell_back=served_by != self.settings.model
            or any(getattr(b, "type", "") == "fallback" for b in content),
            thinking_summary=thinking,
        )

    async def generate(self, system: str, user: str, *, cache_system: bool) -> Completion:
        params = self.request_payload(system, user, cache_system=cache_system)
        client = self._async_client()
        with _mapped_errors():
            if self.options["fallback"]:
                msg = await client.beta.messages.create(
                    betas=[FALLBACK_BETA], fallbacks=self.options["fallback"], **params
                )
            else:
                msg = await client.messages.create(**params)
        return self.to_completion(msg)

    def count_tokens(self, system: str, user: str, *, cache_system: bool) -> int:
        """Input tokens via the free ``messages.count_tokens`` endpoint (no inference)."""
        params = self.request_payload(system, user, cache_system=cache_system)
        params = {k: v for k, v in params.items() if k != "max_tokens"}
        with _mapped_errors():
            counted = self._sync_client().messages.count_tokens(**params)
        return int(counted.input_tokens)

    async def aclose(self) -> None:
        close = getattr(self._client, "close", None)
        if close is not None:
            result = close()
            if hasattr(result, "__await__"):
                await result

    # ---- Message Batches: 50% price, results usually within an hour ---------------------

    def submit_batch(self, requests: list[tuple[str, dict[str, Any]]]) -> str:
        if self.options["fallback"]:
            raise ValueError("Message Batches do not accept `fallbacks`; run online instead")
        batch = self._sync_client().messages.batches.create(
            requests=[{"custom_id": cid, "params": params} for cid, params in requests]
        )
        return batch.id

    def batch_status(self, batch_id: str) -> tuple[bool, str]:
        b = self._sync_client().messages.batches.retrieve(batch_id)
        c = b.request_counts
        return (
            b.processing_status == "ended",
            f"{b.processing_status}: {c.processing} processing, {c.succeeded} succeeded, "
            f"{c.errored} errored",
        )

    def batch_results(self, batch_id: str) -> Iterator[tuple[str, Completion | BackendError]]:
        for item in self._sync_client().messages.batches.results(batch_id):
            result = item.result
            if result.type == "succeeded":
                yield item.custom_id, self.to_completion(result.message)
            elif result.type == "errored":
                err = getattr(getattr(result, "error", None), "error", None)
                msg = f"{getattr(err, 'type', 'error')}: {getattr(err, 'message', '')}"
                yield item.custom_id, TransientBackendError(msg)
            else:  # canceled / expired: resubmitted by the next `run --mode batch`
                yield item.custom_id, TransientBackendError(result.type)
