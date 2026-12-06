"""Prompt templates, few-shot selection and label parsing.

Prompts are versioned. A run records the version it used, and resuming a run with a
different version is refused, so published numbers always map to one exact prompt.
Change a prompt by adding a new version, never by editing an old one.

The label definitions follow the ANLI annotation instructions (Nie et al., 2020), where
writers produced hypotheses that are "definitely correct", "definitely incorrect", or
"neither" for a given context.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence

from .data import LABELS, Example

_SYSTEM_V1 = """\
You are an expert annotator for a natural language inference (NLI) dataset.

Each item has a premise (a short passage) and a hypothesis (one statement). Label the \
hypothesis given the premise:

- entailment: the hypothesis is definitely correct given the premise.
- contradiction: the hypothesis is definitely incorrect given the premise.
- neutral: the hypothesis is neither definitely correct nor definitely incorrect given \
the premise.

Read the premise as a careful, well-informed person would. You may use common sense and \
general world knowledge to connect the premise to the hypothesis, but do not assume facts \
that the premise does not support."""

PROMPTS: dict[str, str] = {"v1": _SYSTEM_V1}
DEFAULT_PROMPT = "v1"

# Appended to the system prompt when structured outputs are unavailable or disabled.
_FREEFORM_SUFFIX = (
    "\n\nEnd your response with the label alone on the last line: "
    "entailment, neutral, or contradiction."
)

LABEL_SCHEMA: dict = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": list(LABELS)}},
    "required": ["label"],
    "additionalProperties": False,
}


def render_item(premise: str, hypothesis: str) -> str:
    return f"<premise>\n{premise}\n</premise>\n<hypothesis>\n{hypothesis}\n</hypothesis>"


def select_shots(pool: Sequence[Example], k: int, seed: int = 0) -> list[Example]:
    """Pick ``k`` examples balanced across labels (round-robin e/n/c), deterministically."""
    if k <= 0:
        return []
    rng = random.Random(f"shots:{seed}")
    by_label = {lab: [ex for ex in pool if ex.label == lab] for lab in LABELS}
    for exs in by_label.values():
        rng.shuffle(exs)
    picked: list[Example] = []
    i = 0
    while len(picked) < k and any(by_label.values()):
        lab = LABELS[i % len(LABELS)]
        if by_label[lab]:
            picked.append(by_label[lab].pop())
        i += 1
    rng.shuffle(picked)
    return picked


def build_system_prompt(
    version: str = DEFAULT_PROMPT,
    shots: Sequence[Example] = (),
    structured: bool = True,
) -> str:
    if version not in PROMPTS:
        raise ValueError(f"unknown prompt version {version!r}; known: {sorted(PROMPTS)}")
    text = PROMPTS[version]
    if shots:
        blocks = "\n".join(
            f"<example>\n{render_item(ex.premise, ex.hypothesis)}\n<label>{ex.label}</label>\n"
            "</example>"
            for ex in shots
        )
        text += f"\n\nLabeled examples from the same dataset:\n\n<examples>\n{blocks}\n</examples>"
    if not structured:
        text += _FREEFORM_SUFFIX
    return text


_LABEL_RE = re.compile(r"\b(entailment|neutral|contradiction)\b", re.IGNORECASE)


def parse_label(text: str | None) -> str | None:
    """Extract a label from model output.

    Accepts the structured-output JSON (``{"label": "neutral"}``) and falls back to the
    last label word in free text. Returns ``None`` when no label can be found.
    """
    if not text or not text.strip():
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        obj = None
    if isinstance(obj, dict):
        obj = obj.get("label")
    if isinstance(obj, str) and obj.strip().lower() in LABELS:
        return obj.strip().lower()
    matches = _LABEL_RE.findall(text)
    return matches[-1].lower() if matches else None
