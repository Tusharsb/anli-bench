<!-- For a leaderboard entry, fill in the checklist. For other changes, delete it and
     describe the change and how you tested it. -->

## Leaderboard entry

- **Entry:** `results/<entry>/`
- **Model (exact version):**
- **Backend and serving setup** (API, or server and quantization for open weights):
- **Effort / shots / prompt version:**

Checklist:

- [ ] Settings were chosen on **dev**; **test** was run once with the same settings.
- [ ] The prompt is an unchanged version from `src/anli_bench/prompts.py`.
- [ ] Both runs cover the full split with no API errors left.
- [ ] `anli-bench validate results/<entry>` passes.
- [ ] `anli-bench leaderboard` was run and the README change is included.
- [ ] `predictions.jsonl` and `summary.json` were not edited by hand.
