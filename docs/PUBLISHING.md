# Publishing this benchmark

There are two ways to share this work: as a standalone repository, or as a pull request to
an existing one.

## Upstream status

[facebookresearch/anli](https://github.com/facebookresearch/anli) has been **archived**
(read-only) since 2022. It cannot accept pull requests, so its README leaderboard cannot be
updated through GitHub. The dataset's own README asks leaderboard submitters to contact
the authors with a link to public code, the parameter count, the training data, and dev
and test results for each round. `results/<entry>/` holds everything except the parameter
count and training data, which `meta.json` can carry as `parameters` and `notes`.

## Option A: publish as its own repository (recommended)

This repository is ready to publish as it is: it has a license, CI, contributor docs, and
an empty leaderboard.

```bash
git init -b main
git add .
git commit -m "Initial commit: ANLI benchmark harness with open leaderboard"
gh repo create <owner>/anli-bench --public --source . --push
```

After the first push:

1. Check that the **CI** workflow passes on `main`.
2. In the repository settings, protect `main` and require the CI check, so that a
   leaderboard pull request cannot merge with an invalid entry.
3. Add the first entries (for example Claude Fable 5.2 at a few effort levels) through
   the normal pull request flow in CONTRIBUTING.md, so the first rows are validated like
   everyone else's.

## Option B: contribute to an existing repository

The package depends only on `anthropic` (plus `openai` for that backend) and keeps all of
its logic under `src/anli_bench/`, so it can be moved into another project:

1. Fork the target repository and create a branch.
2. Copy `src/anli_bench/` into the target's source tree (for example as
   `contrib/anli_bench/`), and `tests/` alongside it.
3. Add `anthropic>=2.17,<3` (and optionally `openai>=1.50`) to the target's dependencies,
   or into an optional dependency group.
4. Run the target's lint and test setup, plus `pytest` on the copied tests.
5. Open the pull request. Describe the purpose, the CLI, and the scoring rules from
   docs/METHODOLOGY.md, and link the leaderboard if this repository is also published.

If the target already runs ANLI (for example, EleutherAI's lm-evaluation-harness has
`anli_r1`–`anli_r3` tasks), a smaller contribution may fit better there, such as a model
backend. Read that project's contributing guide first.
