# Team workflow

Junchi Fan (`JC12138-tech`) and Chenzhe Zhang (`ZhangCZ03`). GitHub status checked on **2026-12-01**: ZhangCZ03 has a pending **write** invitation, created on 2026-11-29; collaborator access is not yet active. Sign in as ZhangCZ03 and [accept the repository invitation](https://github.com/JC12138-tech/vggt-budget-allocation/invitations).

Current code, the completed common-start experiment and the latest v5 poster are on [`main`](https://github.com/JC12138-tech/vggt-budget-allocation). [PR #1](https://github.com/JC12138-tech/vggt-budget-allocation/pull/1) records their integration. Start with [current results](results/common_start_v1/README.md) and the [poster](results/poster_v5/README.md). The experiment is complete; CI and checkout do not launch GPU experiments.

1. Pull `main` and create a topic branch. Codex-created topic branches use the `codex/` prefix.
2. Keep large datasets and outputs local.
3. Run `python -m unittest discover -s tests -v` in Linux. CPU-only setup tests can run `test_budget_setup.py` without PyTorch.
4. Open a pull request with behavior, validation and limitations; have the other member review geometry changes.
5. Freeze split, queries, budgets and preprocessing before final comparisons. Record later protocol changes explicitly.

Quick read-only audit: `python scripts/check_common_start_results.py`. This verifies
all 114 published records and the paired token allocation without GPU, weights or
source photographs. View the existing results before launching any expensive rerun.
The shell wrappers use the author's local `learning3d` environment and data paths.
A separate computer needs its own data/environment setup; do not rewrite the
published frozen plans or claim that a fresh clone contains dense predictions.

Share reviewed small CSV/JSON records under `results/`, including source/checkpoint revisions, scene, seed, metric, timing scope and failures. Missing values stay missing. A test-GT oracle is only an analysis reference; test-time selection cannot use GT.

The repository is private. Use individual GitHub authentication, never shared tokens. Write access permits topic branches and pull requests. Agree before inviting more people or changing visibility.
