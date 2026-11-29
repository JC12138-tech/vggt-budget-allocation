# Team workflow

Junchi Fan (`JC12138-tech`) and Chenzhe Zhang (`ZhangCZ03`). Collaborator access becomes active after the GitHub invitation is accepted.

Current code and completed formal results are on `experiment/eth3d-pilot`, in [draft PR #1](https://github.com/JC12138-tech/vggt-budget-allocation/pull/1). Check out that branch until review/merge. Start with [formal results](results/formal_v1/README.md). The formal run is complete; CI and checkout do not launch GPU experiments.

1. Pull `main`; create a branch such as `data/eth3d-pipes` or `eval/depth-alignment`.
2. Keep large datasets and outputs local.
3. Run `python -m unittest discover -s tests -v` in Linux. CPU-only setup tests can run `test_budget_setup.py` without PyTorch.
4. Open a pull request with behavior, validation and limitations; have the other member review geometry changes.
5. Freeze split, queries, budgets and preprocessing before final comparisons. Record later protocol changes explicitly.

Share reviewed small CSV/JSON records under `results/`, including source/checkpoint revisions, scene, seed, metric, timing scope and failures. Missing values stay missing. A test-GT oracle is only an analysis reference; test-time selection cannot use GT.

The repository is private. Use individual GitHub authentication, never shared tokens. Write access permits topic branches and pull requests. Agree before inviting more people or changing visibility.
