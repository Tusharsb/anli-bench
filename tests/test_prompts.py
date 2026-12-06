import pytest

from anli_bench.config import RunConfig
from anli_bench.data import load_split
from anli_bench.prompts import build_system_prompt, parse_label, select_shots


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"label": "entailment"}', "entailment"),
        ('{"label": "Neutral "}', "neutral"),
        ('"contradiction"', "contradiction"),
        ("The hypothesis is not supported, so: neutral", "neutral"),
        ("Not entailment.\nContradiction", "contradiction"),
        ('{"label": "maybe"}', None),
        ("I cannot tell.", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_label(text, expected):
    assert parse_label(text) == expected


def test_select_shots_is_balanced_and_deterministic(data_dir):
    pool = load_split("r1", "train", data_dir)
    shots = select_shots(pool, 6, seed=0)
    assert [s.uid for s in shots] == [s.uid for s in select_shots(pool, 6, seed=0)]
    assert (
        sorted(s.label for s in shots)
        == ["contradiction"] * 2 + ["entailment"] * 2 + ["neutral"] * 2
    )
    assert select_shots(pool, 0) == []
    assert len(select_shots(pool, 1000)) == len(pool)


def test_system_prompt_variants(data_dir):
    base = build_system_prompt("v1")
    assert "entailment" in base and "<examples>" not in base
    shots = select_shots(load_split("r1", "train", data_dir), 3)
    with_shots = build_system_prompt("v1", shots)
    assert with_shots.startswith(base) and with_shots.count("<example>") == 3
    assert "last line" in build_system_prompt("v1", structured=False)
    with pytest.raises(ValueError):
        build_system_prompt("nope")


def test_config_names_and_round_trip():
    name = RunConfig(split="test", shots=4, structured=False, effort="high").default_run_name()
    assert name == "claude-fable-5-2_test_prompt-v1_effort-high_shots-4_freeform"
    name = RunConfig(model="org/model:7b", options={"base_url": "http://x", "fallback": None})
    assert name.default_run_name(frozenset({"base_url"})) == (
        "org-model-7b_dev_prompt-v1_effort-default_shots-0"
    )
    cfg = RunConfig(limit=5, options={"thinking_summary": True})
    assert RunConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError):
        RunConfig(split="train2")
