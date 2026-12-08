# Adding a backend

A backend sends one ANLI item to a model and returns the reply. Everything else - data
loading, prompts, retries of failed items, scoring, reports, the leaderboard - is shared.

Before writing one, check whether the provider offers an OpenAI-compatible Chat
Completions endpoint. Many do (vLLM, Ollama, LM Studio, OpenRouter, Together, Groq,
Google's Gemini compatibility endpoint, and others). If it does, the built-in `openai`
backend already works:

```bash
anli-bench run --backend openai --model <model> --opt base_url=<endpoint> \
    --opt api_key_env=<ENV_VAR_WITH_KEY>
```

## The interface

Subclass `anli_bench.backends.Backend` and implement two methods:

```python
from typing import Any, ClassVar

from anli_bench.backends import (
    Backend,
    Completion,
    FatalBackendError,
    TransientBackendError,
)
from anli_bench.prompts import LABEL_SCHEMA


class ExampleBackend(Backend):
    name = "example"  # used with --backend example
    option_defaults: ClassVar[dict[str, Any]] = {"region": "us"}  # accepted --opt keys
    non_identity_options = frozenset()  # options that do not change outputs (endpoints)
    effort_levels = ("low", "high")  # accepted --effort values; () if unsupported
    default_effort = None  # used when --effort is not given

    def request_payload(self, system: str, user: str, *, cache_system: bool) -> dict:
        """The provider request for one item. --dry-run prints this."""
        s = self.settings  # model, max_tokens, effort, structured, options
        payload = {"model": s.model, "system": system, "prompt": user, "max_tokens": s.max_tokens}
        if s.structured:
            payload["json_schema"] = LABEL_SCHEMA  # {"label": "entailment" | ...}
        return payload

    async def generate(self, system: str, user: str, *, cache_system: bool) -> Completion:
        try:
            reply = await my_sdk_call(
                **self.request_payload(system, user, cache_system=cache_system)
            )
        except MyAuthError as e:  # would fail for every item: stop the run
            raise FatalBackendError(str(e)) from e
        except MyRateLimitError as e:  # retried on the next invocation
            raise TransientBackendError(str(e), status_code=429) from e
        return Completion(
            text=reply.text,  # JSON {"label": ...} or free text
            stop_reason="end",  # "end" | "max_tokens" | "refusal" | other
            model=reply.model,  # the model that actually answered
            usage={"input_tokens": reply.in_tokens, "output_tokens": reply.out_tokens},
            request_id=reply.id,
        )
```

Rules that keep results comparable:

- **Send `system` and `user` as given.** Do not add instructions. The prompt is part of the
  benchmark definition.
- **Map errors correctly.** Raise `FatalBackendError` for problems that affect every item
  (bad credentials, unknown model, invalid parameter): the run stops instead of sending the
  whole split. Raise `TransientBackendError` for problems that may go away (rate limits
  after the SDK's own retries, server errors): the item is recorded and retried later.
  Let the provider SDK do its normal retries first.
- **Report refusals as `stop_reason="refusal"`** and truncation as `"max_tokens"`. Both are
  scored as wrong, and the report counts them separately.
- **Set `fell_back=True`** if the provider can answer with a different model than the one
  requested. Such answers are flagged in the report.
- **Report usage** with the keys `input_tokens`, `output_tokens` and, where available,
  `cache_read_input_tokens` and `cache_creation_input_tokens`. To get cost estimates, add
  the model's prices to `src/anli_bench/pricing.py`.
- **Token counting is optional.** If the provider counts input tokens for free, implement
  `count_tokens(system, user, *, cache_system)` so `anli-bench estimate` can use exact
  input counts; otherwise it approximates from characters.
- **Batch APIs are optional.** Set `supports_batch = True` and implement `submit_batch`,
  `batch_status` and `batch_results`; see `backends/anthropic_backend.py`.
- `aclose()` is called once at the end of an online run; close clients there.
- Accept an injected `client` in the constructor (the base class stores it as
  `self._client`), so tests can pass a fake.

## Registering it

**In this repository:** add the class under `src/anli_bench/backends/`, register it in
`_BUILTIN` in `backends/__init__.py`, put its SDK in an optional dependency group in
`pyproject.toml`, and add offline tests with a fake client (see `tests/test_backends.py`).

**In your own package:** declare an entry point, and `anli-bench` will find it after
`pip install`:

```toml
[project.entry-points."anli_bench.backends"]
example = "my_package.example_backend:ExampleBackend"
```

Check it with `anli-bench backends`, then try `anli-bench run --backend example --model
<model> --dry-run` and a `--limit 10` pilot.
