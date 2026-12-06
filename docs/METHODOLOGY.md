# Methodology

This page describes exactly how a score is produced, so that readers can judge what a
leaderboard number means and contributors can reproduce one.

## Data

ANLI v1.0 (`anli_v1.0.zip`, SHA-256 `e5c058f2…820bf`), downloaded from the dataset authors'
server and verified on download. The splits used for scoring are dev and test of rounds 1–3:

| Round | Dev | Test | Premise sources |
|---|---:|---:|---|
| A1 | 1,000 | 1,000 | Wikipedia |
| A2 | 1,000 | 1,000 | Wikipedia |
| A3 | 1,200 | 1,200 | Wikipedia, news, fiction, formal/legal, procedural/causal, RTE (200 each on test) |

The loader refuses a split whose size differs from these numbers. Labels are mapped
`e → entailment`, `n → neutral`, `c → contradiction`.

## Prompt

Prompt version `v1` (`src/anli_bench/prompts.py`). The system prompt defines the labels in
the terms of the ANLI annotation instructions: entailment is "definitely correct given the
premise", contradiction is "definitely incorrect", neutral is "neither". It allows common
sense and world knowledge but not assumptions the premise does not support. The user turn
is:

```
<premise>
…
</premise>
<hypothesis>
…
</hypothesis>
```

The prompt was written once, from the annotation guidelines, before any test-set
evaluation. Prompts are versioned: a run records its version, a run directory refuses a
different version, and changes add a new version instead of editing an old one.

**Few-shot** (`--shots k`, default 0) appends k examples from the same round's **train**
split to the system prompt. They are balanced across labels and fixed by `--seed`.

## Answer format and parsing

With structured output (the default), the backend asks for JSON matching
`{"label": "entailment" | "neutral" | "contradiction"}` through the provider's schema
feature: `output_config.format` for Claude, `response_format` (`json_schema`) for
OpenAI-compatible servers. With `--freeform`, the prompt asks for the label on the last
line.

The parser reads the JSON label if there is one and otherwise takes the **last**
occurrence of a label word in the reply. If neither exists, the answer is *unparsed*.

## Reasoning and decoding

Models run with their normal reasoning behaviour. Effort is a recorded setting: Claude
runs default to `output_config.effort = "high"`; other backends use the provider default
unless `--effort` is given. `--max-tokens` (default 16,000) caps reasoning plus answer.
Sampling parameters such as temperature are not set: several current models reject them,
and leaving them unset treats every model the same.

Answers are therefore not guaranteed to be deterministic. The 95% intervals cover sampling
of items, not run-to-run variation; repeat a run with another `--run-dir` to measure that.

## Scoring

- **Accuracy** per round, and *ANLI* = accuracy over all 3,200 test items.
- **Refusals, truncated answers (`max_tokens`) and unparsed answers count as wrong.** They
  are the model's outputs under the benchmark settings. The report counts each kind.
- **API errors are not scored.** Rate limits that outlast the SDK's retries and server
  errors are recorded, retried on the next invocation, and mark the run *partial* until
  none remain. Partial runs are not ranked.
- **95% confidence intervals** use the Wilson score interval.
- **Comparisons** between runs (`anli-bench compare`) use the exact McNemar test on the
  items both runs scored.
- Also reported: precision, recall and F1 per label, macro F1, the confusion matrix, A3
  accuracy by genre, token usage, and estimated cost at list prices.

## Fallback models

Claude's API offers a server-side refusal fallback, which re-runs a refused request on
another model. It is **off** by default here, because a row must show what the named model
does. If a contributor enables it (`--opt fallback=default`), answers from the fallback
model are counted, flagged per item (`fell_back`, `served_by`), and totalled in the report.

## Known limitations

- **Contamination.** ANLI has been public since 2019, and its test labels are public. A
  model may have seen the test items in training. This benchmark cannot detect that.
- **Prompt sensitivity.** One fixed prompt is fair across models but not optimal for each.
  Scores under other prompts may differ by several points.
- **Label noise.** Gold labels were verified by two or three annotators, but some items
  remain debatable. The ceiling is below 100%.
- **Different reasoning budgets.** Effort settings are not equivalent across providers.
  Compare rows with their setup column in view.
