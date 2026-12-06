"""Prediction records: one JSON object per item in ``predictions.jsonl``.

Records hold the uid, gold label and the model's answer, never the premise or
hypothesis text, so they can be published without redistributing the dataset.
"""

from __future__ import annotations

from typing import Any

from .backends import Completion
from .data import Example
from .prompts import parse_label


def base_record(ex: Example) -> dict[str, Any]:
    return {
        "uid": ex.uid,
        "round": ex.round,
        "split": ex.split,
        "genre": ex.genre,
        "gold": ex.label,
    }


def record_from_completion(
    ex: Example,
    comp: Completion,
    *,
    requested_model: str,
    mode: str,
    latency_s: float | None = None,
) -> dict[str, Any]:
    pred = None if comp.stop_reason == "refusal" else parse_label(comp.text)
    rec = base_record(ex)
    rec.update(
        {
            "pred": pred,
            "correct": pred == ex.label,
            "stop_reason": comp.stop_reason,
            "refusal_category": comp.refusal_category,
            "served_by": comp.model or requested_model,
            "fell_back": comp.fell_back,
            "text": comp.text,
            "usage": comp.usage,
            "request_id": comp.request_id,
            "mode": mode,
            "latency_s": None if latency_s is None else round(latency_s, 3),
            "error": None,
        }
    )
    if comp.thinking_summary is not None:
        rec["thinking_summary"] = comp.thinking_summary
    return rec


def error_record(ex: Example, error: str, *, mode: str, status_code: int | None = None) -> dict:
    rec = base_record(ex)
    rec.update(
        {"pred": None, "correct": False, "mode": mode, "error": error, "status_code": status_code}
    )
    return rec
