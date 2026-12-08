"""Shared fixtures: a synthetic ANLI tree with official split sizes, and fake API clients."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from anli_bench.data import ANLI_DIRNAME, EXPECTED_SIZES

GENRES = ("news", "fiction", "procedural/causal", "legal/formal", "wikipedia", "rte")
SHORT = ("e", "n", "c")
FULL = {"e": "entailment", "n": "neutral", "c": "contradiction"}


def _rows(round_: str, split: str, n: int) -> list[dict]:
    rows = []
    for i in range(n):
        lab = SHORT[i % 3]
        rows.append(
            {
                "uid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{round_}/{split}/{i}")),
                "context": f"Premise {round_} {split} {i}.",
                "hypothesis": f"Hypothesis {round_} {split} {i} gold={FULL[lab]}",
                "label": lab,
                "reason": "synthetic",
                "genre": GENRES[i % len(GENRES)] if round_ == "r3" else "wikipedia",
                "model_label": "n",
                "emturk": False,
                "tag": f"{round_}_{split}",
            }
        )
    return rows


def write_fake_anli(data_dir: Path, train_size: int = 30) -> Path:
    for r in ("r1", "r2", "r3"):
        d = data_dir / ANLI_DIRNAME / r.upper()
        d.mkdir(parents=True, exist_ok=True)
        for split in ("train", "dev", "test"):
            n = EXPECTED_SIZES.get((r, split), train_size)
            with (d / f"{split}.jsonl").open("w") as f:
                for row in _rows(r, split, n):
                    f.write(json.dumps(row) + "\n")
    return data_dir


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return write_fake_anli(tmp_path / "data")


def gold_from_params(params: dict) -> str:
    text = params["messages"][0]["content"]
    return text.split("gold=")[1].split("\n")[0].strip()


def make_message(params: dict, label: str | None, *, stop_reason: str = "end_turn", **extra):
    text = json.dumps({"label": label}) if label else ""
    usage = SimpleNamespace(
        input_tokens=200,
        output_tokens=300,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
    )
    return SimpleNamespace(
        id="msg_fake",
        model=extra.get("model", params["model"]),
        content=[SimpleNamespace(type="text", text=text)] if text else [],
        stop_reason=stop_reason,
        stop_details=extra.get("stop_details"),
        usage=usage,
    )


def mostly_right(params: dict):
    """Answers correctly except it says 'neutral' for every gold contradiction."""
    gold = gold_from_params(params)
    return make_message(params, "neutral" if gold == "contradiction" else gold)


class FakeBatches:
    def __init__(self, responder=mostly_right):
        self.responder = responder
        self.created: list[list[dict]] = []
        self.status = "in_progress"
        self.result_override: dict[str, SimpleNamespace] = {}

    def create(self, requests):
        self.created.append(list(requests))
        return SimpleNamespace(id=f"msgbatch_{len(self.created)}", processing_status="in_progress")

    def retrieve(self, batch_id):
        counts = SimpleNamespace(processing=1, succeeded=0, errored=0)
        return SimpleNamespace(id=batch_id, processing_status=self.status, request_counts=counts)

    def results(self, batch_id):
        reqs = self.created[int(batch_id.split("_")[1]) - 1]
        for r in reqs:
            if r["custom_id"] in self.result_override:
                result = self.result_override[r["custom_id"]]
            else:
                result = SimpleNamespace(type="succeeded", message=self.responder(r["params"]))
            yield SimpleNamespace(custom_id=r["custom_id"], result=result)


class FakeMessages:
    def __init__(self, responder):
        self.responder = responder
        self.calls: list[dict] = []
        self.counted: list[dict] = []
        self.batches = FakeBatches(responder)

    async def create(self, **params):
        self.calls.append(params)
        result = self.responder(params)
        if isinstance(result, BaseException):
            raise result
        return result

    def count_tokens(self, **params):
        """Free token counting: one token per 4 characters of system prompt and user turn."""
        assert "max_tokens" not in params
        self.counted.append(params)
        text = params["system"][0]["text"] + params["messages"][0]["content"]
        return SimpleNamespace(input_tokens=len(text) // 4)


class FakeAnthropicClient:
    """Stands in for both anthropic.AsyncAnthropic (messages.create) and the batch API."""

    def __init__(self, responder=mostly_right):
        self.messages = FakeMessages(responder)
        self.beta = SimpleNamespace(messages=FakeMessages(responder))


def anthropic_backend(cfg, client=None):
    from anli_bench.backends.anthropic_backend import AnthropicBackend

    return AnthropicBackend(cfg.settings(), client or FakeAnthropicClient())
