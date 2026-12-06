"""Any model served through an OpenAI-compatible Chat Completions endpoint.

This covers OpenAI itself and the many servers that implement the same API (for example
vLLM, Ollama, LM Studio, OpenRouter, Together, and Google's OpenAI-compatible Gemini
endpoint). Install with ``pip install 'anli-bench[openai]'``.

Options (``--opt key=value``):

- ``base_url``: the endpoint, e.g. ``http://localhost:8000/v1`` (default: OpenAI).
- ``api_key_env``: name of the environment variable holding the key
  (default ``OPENAI_API_KEY``). Local servers usually accept any value.
- ``max_tokens_param``: ``max_completion_tokens`` (default; OpenAI reasoning models
  require it) or ``max_tokens`` (many other servers).

``--effort`` is sent as ``reasoning_effort``. ``--structured`` (the default) sends a
``json_schema`` response format; use ``--freeform`` for servers that do not support it.
"""

from __future__ import annotations

import os
from typing import Any, ClassVar

from ..prompts import LABEL_SCHEMA
from .base import Backend, BackendSettings, Completion, FatalBackendError, TransientBackendError


class OpenAICompatBackend(Backend):
    name = "openai"
    option_defaults: ClassVar[dict[str, Any]] = {
        "base_url": None,
        "api_key_env": "OPENAI_API_KEY",
        "max_tokens_param": "max_completion_tokens",
    }
    non_identity_options = frozenset({"base_url", "api_key_env"})
    effort_levels = ("minimal", "low", "medium", "high")

    def __init__(self, settings: BackendSettings, client: Any = None):
        super().__init__(settings, client)
        if self.options["max_tokens_param"] not in ("max_completion_tokens", "max_tokens"):
            raise ValueError("max_tokens_param must be max_completion_tokens or max_tokens")

    def _client_or_create(self) -> Any:
        if self._client is None:
            try:
                import openai
            except ImportError as e:
                raise FatalBackendError(
                    "the openai backend needs the openai package: pip install 'anli-bench[openai]'"
                ) from e
            key = os.environ.get(self.options["api_key_env"])
            if not key and not self.options["base_url"]:
                raise FatalBackendError(f"set {self.options['api_key_env']} for the openai backend")
            self._client = openai.AsyncOpenAI(
                api_key=key or "not-needed", base_url=self.options["base_url"], max_retries=8
            )
        return self._client

    def request_payload(self, system: str, user: str, *, cache_system: bool) -> dict[str, Any]:
        s = self.settings
        payload: dict[str, Any] = {
            "model": s.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            self.options["max_tokens_param"]: s.max_tokens,
        }
        if s.effort:
            payload["reasoning_effort"] = s.effort
        if s.structured:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "nli_label", "schema": LABEL_SCHEMA, "strict": True},
            }
        return payload

    async def generate(self, system: str, user: str, *, cache_system: bool) -> Completion:
        import openai

        client = self._client_or_create()
        payload = self.request_payload(system, user, cache_system=cache_system)
        try:
            resp = await client.chat.completions.create(**payload)
        except (
            openai.AuthenticationError,
            openai.PermissionDeniedError,
            openai.NotFoundError,
            openai.BadRequestError,
        ) as e:
            raise FatalBackendError(f"{type(e).__name__}: {e.message}") from e
        except openai.APIStatusError as e:
            raise TransientBackendError(f"{type(e).__name__}: {e.message}", e.status_code) from e
        except openai.APIConnectionError as e:
            raise TransientBackendError(f"{type(e).__name__}: {e}") from e

        choice = resp.choices[0]
        message = choice.message
        refusal = getattr(message, "refusal", None)
        finish = choice.finish_reason
        stop = (
            "refusal"
            if refusal or finish == "content_filter"
            else {"stop": "end", "length": "max_tokens"}.get(finish, finish)
        )
        usage = getattr(resp, "usage", None)
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        return Completion(
            text=message.content or "",
            stop_reason=stop,
            model=resp.model or self.settings.model,
            usage={
                "input_tokens": prompt - cached,
                "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "cache_read_input_tokens": cached,
            },
            request_id=getattr(resp, "id", None),
            # Servers often report a resolved name (e.g. a dated snapshot); not a fallback.
            fell_back=False,
        )

    async def aclose(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            await self._client.close()
