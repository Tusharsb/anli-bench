# Contributing

There are three kinds of contribution: a leaderboard result, a new backend, and changes to
the tool itself.

## 1. Adding a result to the leaderboard

A leaderboard entry is a directory `results/<entry>/` with the predictions of one model
and setup on the full **test** split and, recommended, the **dev** split. The table in
README.md is generated from these directories, and CI checks every entry against the
official labels.

### Steps

1. **Install and download the data.**

   ```bash
   pip install -e '.[dev,openai]'
   anli-bench download
   ```

2. **Estimate, then pilot on dev.** See what each step costs, check that answers parse,
   and measure output tokens:

   ```bash
   anli-bench estimate --model <model> [--backend ...] [--effort ...]
   anli-bench run --model <model> [--backend ...] [--effort ...] --limit 20
   anli-bench estimate --model <model> [--backend ...] [--effort ...]   # now measured
   ```

   Look at `Unparsed`, `Truncated` and `Refusals` in the report. If many answers do not
   parse, try `--freeform` or raise `--max-tokens`; do not change the prompt (see below).
   Settings sweeps (effort, shots) belong on a dev sample such as `--limit 100`, compared
   with `anli-bench compare`.

3. **Full test run, and a full dev run if you can, with the same settings.**

   ```bash
   anli-bench run --model <model> ... --split test --max-cost <USD> --yes
   anli-bench run --model <model> ... --split dev  --max-cost <USD> --yes   # recommended
   ```

   Runs of more than 300 requests use the provider's batch API when the backend has one
   (half price for Claude). The full dev run fills the leaderboard's Dev column and is
   what the ANLI authors ask for, but it is optional. If a run ends with API errors, run
   the same command again until none are left.

4. **Export the runs into one entry.** Use a descriptive, lowercase entry name such as
   `claude-fable-5-2_effort-high_zero-shot` or `llama-3.1-70b-instruct_zero-shot`.

   ```bash
   anli-bench export runs/<test-run> results/<entry> \
       --name "Claude Fable 5.2" --provider "Anthropic" --submitted-by <github-handle> \
       --parameters undisclosed --notes "Anthropic API, Message Batches"
   anli-bench export runs/<dev-run> results/<entry>    # if you ran full dev
   ```

   This writes `results/<entry>/meta.json`. Edit it if needed; the required fields are
   `name`, `provider`, `submitted_by` and `date`.

5. **Validate and regenerate the table.**

   ```bash
   anli-bench validate results/<entry>
   anli-bench leaderboard
   ```

6. **Open a pull request** with `results/<entry>/` and the updated `README.md`. Fill in
   the checklist in the pull request template.

### Rules for entries

- **Use the standard prompt.** Leaderboard rows compare models, so every entry uses a
  prompt version from `src/anli_bench/prompts.py` unchanged. A new prompt is a code change
  (section 3) that adds a new version; it is never an edit to an existing one.
- **Choose settings on dev, report test once.** This is the dataset authors' rule. Effort
  sweeps and few-shot experiments belong on dev; `anli-bench compare` helps.
- **Full splits only.** Partial runs are not ranked. Every item must have an answer;
  refusals and unparseable answers count as wrong and stay in.
- **No hand edits** to `predictions.jsonl` or `summary.json`. `validate` recomputes
  everything from the predictions and the official labels.
- **Say what was run.** Name the exact model version, the serving setup for open-weight
  models (quantization, server), and anything unusual, in `meta.json` `notes`.
- **One entry per model and setup.** A different effort level or shot count is a separate
  entry.

## 2. Adding a backend

To evaluate a provider that has its own API, write a `Backend` subclass. It needs two
methods. See [docs/ADDING_A_BACKEND.md](docs/ADDING_A_BACKEND.md). Backends can live in
this repository (add tests with a fake client, no network) or in your own package via an
entry point.

## 3. Changing the tool

```bash
pip install -e '.[dev,openai]'
ruff check . && ruff format --check .
pytest
```

Tests run offline with fake clients and a synthetic copy of ANLI; they need no API key.
Keep it that way: no test may call a real API.

Changes that would alter scores for existing entries (prompts, label parsing, scoring
rules) need a clear reason in the pull request, and a new prompt version rather than an
edited one.
