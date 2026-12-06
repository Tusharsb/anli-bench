import asyncio
import json
from types import SimpleNamespace

import httpx2
import openai
import pytest

from anli_bench import backends
from anli_bench.backends import (
    Backend,
    BackendSettings,
    FatalBackendError,
    TransientBackendError,
    get_backend_class,
    infer_backend,
)
from anli_bench.backends.anthropic_backend import AnthropicBackend
from anli_bench.backends.openai_compat import OpenAICompatBackend
from anli_bench.config import RunConfig, parse_option
from anli_bench.prompts import LABEL_SCHEMA

_REQ = httpx2.Request("POST", "http://localhost/v1/chat/completions")


def test_registry():
    assert get_backend_class("anthropic") is AnthropicBackend
    assert get_backend_class("openai") is OpenAICompatBackend
    assert infer_backend("claude-fable-5-2") == "anthropic"
    assert infer_backend("gpt-5") == "openai"
    with pytest.raises(ValueError, match="unknown backend"):
        get_backend_class("nope")


def test_registry_rejects_non_backend(monkeypatch):
    monkeypatch.setitem(backends._BUILTIN, "bogus", "anli_bench.config:RunConfig")
    with pytest.raises(TypeError):
        get_backend_class("bogus")


def test_backend_validates_options_and_effort():
    with pytest.raises(ValueError, match="does not accept options"):
        AnthropicBackend(BackendSettings(model="claude-x", options={"base_url": "x"}))
    with pytest.raises(ValueError, match="--effort"):
        AnthropicBackend(BackendSettings(model="claude-x", effort="minimal"))
    with pytest.raises(ValueError, match="fallback"):
        AnthropicBackend(BackendSettings(model="claude-x", options={"fallback": "opus"}))


def test_parse_option():
    assert parse_option("base_url=http://x:1/v1") == ("base_url", "http://x:1/v1")
    assert parse_option("thinking_summary=true") == ("thinking_summary", True)
    assert parse_option("n=3") == ("n", 3)
    assert parse_option("fallback=none") == ("fallback", None)
    with pytest.raises(ValueError):
        parse_option("novalue")


def test_anthropic_payload():
    b = AnthropicBackend(BackendSettings(model="claude-fable-5-2", effort="high"))
    p = b.request_payload("SYS", "USER", cache_system=False)
    assert p["output_config"] == {
        "effort": "high",
        "format": {"type": "json_schema", "schema": LABEL_SCHEMA},
    }
    assert "thinking" not in p and "temperature" not in p
    assert "cache_control" not in p["system"][0]

    b = AnthropicBackend(
        BackendSettings(model="m", structured=False, options={"thinking_summary": True})
    )
    p = b.request_payload("SYS", "USER", cache_system=True)
    assert "output_config" not in p
    assert p["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert p["thinking"] == {"type": "adaptive", "display": "summarized"}


# ---- OpenAI-compatible backend ----------------------------------------------------------


class FakeChat:
    def __init__(self, respond):
        self.respond = respond
        self.calls = []

    async def create(self, **payload):
        self.calls.append(payload)
        out = self.respond(payload)
        if isinstance(out, BaseException):
            raise out
        return out


def _chat_response(content, finish="stop", refusal=None, model="served-model"):
    usage = SimpleNamespace(
        prompt_tokens=120,
        completion_tokens=40,
        prompt_tokens_details=SimpleNamespace(cached_tokens=20),
    )
    msg = SimpleNamespace(content=content, refusal=refusal)
    return SimpleNamespace(
        id="chatcmpl-1",
        model=model,
        choices=[SimpleNamespace(message=msg, finish_reason=finish)],
        usage=usage,
    )


def _openai_backend(respond, **settings):
    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeChat(respond)))
    s = BackendSettings(model="my-model", **settings)
    return OpenAICompatBackend(s, client), client.chat.completions


def test_openai_payload_and_completion():
    backend, chat = _openai_backend(
        lambda p: _chat_response(json.dumps({"label": "neutral"})), effort="low"
    )
    comp = asyncio.run(backend.generate("SYS", "USER", cache_system=False))
    payload = chat.calls[0]
    assert payload["messages"][0] == {"role": "system", "content": "SYS"}
    assert payload["max_completion_tokens"] == 16000 and payload["reasoning_effort"] == "low"
    assert payload["response_format"]["json_schema"]["schema"] == LABEL_SCHEMA
    assert comp.text == '{"label": "neutral"}' and comp.stop_reason == "end"
    assert comp.usage == {"input_tokens": 100, "output_tokens": 40, "cache_read_input_tokens": 20}
    assert comp.model == "served-model" and not comp.fell_back


def test_openai_options_and_stop_reasons():
    backend, chat = _openai_backend(
        lambda p: _chat_response(None, refusal="I can't help"),
        structured=False,
        options={"max_tokens_param": "max_tokens", "base_url": "http://localhost:8000/v1"},
    )
    comp = asyncio.run(backend.generate("SYS", "USER", cache_system=False))
    assert comp.stop_reason == "refusal" and comp.text == ""
    assert "response_format" not in chat.calls[0] and chat.calls[0]["max_tokens"] == 16000

    backend, _ = _openai_backend(lambda p: _chat_response("neut", finish="length"))
    assert asyncio.run(backend.generate("S", "U", cache_system=False)).stop_reason == "max_tokens"


def test_openai_error_mapping():
    def rate_limited(p):
        return openai.RateLimitError(
            "slow down", response=httpx2.Response(429, request=_REQ), body=None
        )

    backend, _ = _openai_backend(rate_limited)
    with pytest.raises(TransientBackendError) as info:
        asyncio.run(backend.generate("S", "U", cache_system=False))
    assert info.value.status_code == 429

    def not_found(p):
        return openai.NotFoundError(
            "no model", response=httpx2.Response(404, request=_REQ), body=None
        )

    backend, _ = _openai_backend(not_found)
    with pytest.raises(FatalBackendError):
        asyncio.run(backend.generate("S", "U", cache_system=False))


def test_openai_requires_key_without_base_url(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    backend = OpenAICompatBackend(BackendSettings(model="gpt-x"))
    with pytest.raises(FatalBackendError, match="OPENAI_API_KEY"):
        asyncio.run(backend.generate("S", "U", cache_system=False))


def test_custom_backend_end_to_end(tmp_path, data_dir):
    """A contributor's backend only needs request_payload and generate."""
    from anli_bench.backends import Completion
    from anli_bench.data import load, subsample
    from anli_bench.runner import build_system_prompts, prepare_run_dir, run_online

    class AlwaysNeutral(Backend):
        name = "always-neutral"

        def request_payload(self, system, user, *, cache_system):
            return {"system": system, "user": user}

        async def generate(self, system, user, *, cache_system):
            return Completion(text='{"label": "neutral"}', usage={"output_tokens": 1})

    cfg = RunConfig(model="dummy", backend="openai", limit=3)
    examples = subsample(load(cfg.rounds, "dev", data_dir), 3)
    run_dir = tmp_path / "run"
    prepare_run_dir(run_dir, cfg)
    recs = asyncio.run(
        run_online(
            examples,
            cfg,
            build_system_prompts(cfg, data_dir),
            run_dir,
            AlwaysNeutral(BackendSettings(model="dummy")),
        )
    )
    assert all(r["pred"] == "neutral" for r in recs.values()) and len(recs) == 9
