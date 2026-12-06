import asyncio
import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from conftest import FakeAnthropicClient, anthropic_backend, gold_from_params, make_message

from anli_bench.backends import FatalBackendError
from anli_bench.backends.anthropic_backend import FALLBACK_BETA
from anli_bench.config import RunConfig
from anli_bench.data import load, subsample
from anli_bench.metrics import summarize
from anli_bench.runner import (
    BATCHES_FILE,
    ConfigMismatchError,
    build_system_prompts,
    collect_batches,
    load_records,
    prepare_run_dir,
    resolve_config,
    run_online,
    submit_batch,
)

_REQ = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _setup(tmp_path, data_dir, **cfg_kw):
    cfg = resolve_config(RunConfig(limit=10, **cfg_kw))
    examples = subsample(load(cfg.rounds, cfg.split, data_dir), cfg.limit, cfg.seed)
    run_dir = tmp_path / "run"
    prepare_run_dir(run_dir, cfg)
    return cfg, examples, run_dir, build_system_prompts(cfg, data_dir)


def test_effort_defaults_come_from_the_backend():
    assert resolve_config(RunConfig()).effort == "high"
    assert resolve_config(RunConfig(effort="low")).effort == "low"
    assert resolve_config(RunConfig(model="gpt-x")).effort is None


def test_online_run_records_and_resume(tmp_path, data_dir):
    cfg, examples, run_dir, systems = _setup(tmp_path, data_dir)
    client = FakeAnthropicClient()
    backend = anthropic_backend(cfg, client)
    recs = asyncio.run(run_online(examples, cfg, systems, run_dir, backend, concurrency=4))
    assert len(recs) == 30 and len(client.messages.calls) == 30
    s = summarize(recs, cfg.to_dict())
    gold_c = sum(1 for e in examples if e.label == "contradiction")
    assert s["overall"]["correct"] == 30 - gold_c
    rec = next(iter(recs.values()))
    assert rec["served_by"] == "claude-fable-5-2" and rec["fell_back"] is False
    assert rec["usage"]["output_tokens"] == 300 and rec["mode"] == "online"
    assert rec["stop_reason"] == "end"
    assert "premise" not in json.dumps(rec).lower()  # no dataset text in records

    again = FakeAnthropicClient()
    asyncio.run(run_online(examples, cfg, systems, run_dir, anthropic_backend(cfg, again)))
    assert again.messages.calls == []


def test_api_errors_are_recorded_then_retried(tmp_path, data_dir):
    cfg, examples, run_dir, systems = _setup(tmp_path, data_dir)
    flaky_hyp = examples[0].hypothesis

    def flaky(params):
        if flaky_hyp in params["messages"][0]["content"]:
            return anthropic.RateLimitError(
                "rate limited", response=httpx2.Response(429, request=_REQ), body=None
            )
        return make_message(params, gold_from_params(params))

    backend = anthropic_backend(cfg, FakeAnthropicClient(flaky))
    recs = asyncio.run(run_online(examples, cfg, systems, run_dir, backend))
    bad = recs[examples[0].uid]
    assert bad["error"].startswith("RateLimitError") and bad["status_code"] == 429
    assert summarize(recs, cfg.to_dict())["overall"]["api_errors"] == 1

    retry = FakeAnthropicClient()
    recs = asyncio.run(run_online(examples, cfg, systems, run_dir, anthropic_backend(cfg, retry)))
    assert len(retry.messages.calls) == 1
    assert recs[examples[0].uid]["error"] is None


@pytest.mark.parametrize(
    "exc,match",
    [
        (
            anthropic.AuthenticationError(
                "invalid x-api-key", response=httpx2.Response(401, request=_REQ), body=None
            ),
            "ant auth login",
        ),
        (TypeError("Could not resolve authentication method."), "no Anthropic credentials"),
    ],
)
def test_fatal_error_stops_the_run(tmp_path, data_dir, exc, match):
    cfg, examples, run_dir, systems = _setup(tmp_path, data_dir)
    client = FakeAnthropicClient(lambda params: exc)
    with pytest.raises(FatalBackendError, match=match):
        asyncio.run(
            run_online(
                examples, cfg, systems, run_dir, anthropic_backend(cfg, client), concurrency=2
            )
        )
    assert len(client.messages.calls) <= 2
    assert load_records(run_dir) == {}


def test_refusal_and_fallback(tmp_path, data_dir):
    cfg, examples, run_dir, systems = _setup(tmp_path, data_dir, options={"fallback": "default"})

    def respond(params):
        content = params["messages"][0]["content"]
        if content.endswith("0 gold=entailment\n</hypothesis>"):
            details = SimpleNamespace(category="general_harms")
            return make_message(params, None, stop_reason="refusal", stop_details=details)
        if "gold=neutral" in content:
            return make_message(params, "neutral", model="claude-opus-4-8")
        return make_message(params, gold_from_params(params))

    client = FakeAnthropicClient(respond)
    recs = asyncio.run(run_online(examples, cfg, systems, run_dir, anthropic_backend(cfg, client)))
    assert client.messages.calls == []
    call = client.beta.messages.calls[0]
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    refused = [r for r in recs.values() if r["stop_reason"] == "refusal"]
    assert refused and all(r["pred"] is None and not r["correct"] for r in refused)
    assert refused[0]["refusal_category"] == "general_harms"
    fell = [r for r in recs.values() if r["fell_back"]]
    assert fell and all(r["served_by"] == "claude-opus-4-8" for r in fell)


def test_run_dir_is_bound_to_its_setup(tmp_path):
    run_dir = tmp_path / "run"
    prepare_run_dir(run_dir, RunConfig(limit=5))
    prepare_run_dir(run_dir, RunConfig(limit=None, rounds=("r1",)))  # limit/rounds may change
    meta = json.loads((run_dir / "config.json").read_text())
    assert meta["config"]["limit"] is None and meta["config"]["backend"] == "anthropic"
    with pytest.raises(ConfigMismatchError, match="effort"):
        prepare_run_dir(run_dir, RunConfig(effort="low"))
    with pytest.raises(ConfigMismatchError, match="options"):
        prepare_run_dir(run_dir, RunConfig(options={"thinking_summary": True}))


def test_endpoint_options_do_not_bind_the_run_dir(tmp_path):
    run_dir = tmp_path / "run"
    prepare_run_dir(run_dir, RunConfig(model="llama", options={"base_url": "http://a/v1"}))
    prepare_run_dir(run_dir, RunConfig(model="llama", options={"base_url": "http://b/v1"}))


def test_batch_submit_and_collect(tmp_path, data_dir):
    cfg, examples, run_dir, systems = _setup(tmp_path, data_dir)
    client = FakeAnthropicClient()
    backend = anthropic_backend(cfg, client)
    batches = client.messages.batches
    batch_id = submit_batch(examples, cfg, systems, run_dir, backend)
    assert batch_id == "msgbatch_1" and len(batches.created[0]) == 30
    req = batches.created[0][0]
    assert req["custom_id"] == examples[0].uid and req["params"]["model"] == cfg.model
    # Items in an uncollected batch are not submitted twice.
    assert submit_batch(examples, cfg, systems, run_dir, backend) is None

    by_uid = {e.uid: e for e in examples}
    assert not collect_batches(by_uid, cfg, run_dir, backend, wait=False)
    batches.result_override[examples[1].uid] = SimpleNamespace(type="expired")
    errored = SimpleNamespace(error=SimpleNamespace(type="overloaded_error", message="busy"))
    batches.result_override[examples[2].uid] = SimpleNamespace(type="errored", error=errored)

    sleeps = []

    def fake_sleep(s):
        sleeps.append(s)
        batches.status = "ended"

    assert collect_batches(by_uid, cfg, run_dir, backend, sleep=fake_sleep, poll_s=5)
    assert sleeps == [5]
    recs = load_records(run_dir)
    assert len(recs) == 30 and recs[examples[0].uid]["mode"] == "batch"
    assert recs[examples[1].uid]["error"] == "expired"
    assert recs[examples[2].uid]["error"].startswith("overloaded_error")
    assert json.loads((run_dir / BATCHES_FILE).read_text())[0]["collected"] is True

    # The two failed items are resubmitted in a new batch.
    batches.status = "in_progress"
    batches.result_override.clear()
    assert submit_batch(examples, cfg, systems, run_dir, backend) == "msgbatch_2"
    assert len(batches.created[1]) == 2


def test_batch_rejects_fallback(tmp_path, data_dir):
    cfg, examples, run_dir, systems = _setup(tmp_path, data_dir, options={"fallback": "default"})
    with pytest.raises(ValueError, match="fallbacks"):
        submit_batch(examples, cfg, systems, run_dir, anthropic_backend(cfg))
