# Curated measurements

- `capacity_20261128.json`: bounded mixed-scene demo capacity sweep. Seven successful configurations, one OOM under a declared cap; no geometry ground truth.
- `setup_smoke_20261128.json`: one new-runner configuration on four demo images, plus environment/configuration and test counts. Geometry metrics are explicitly unavailable.

- `pilot_20261128/`: measured pipes/courtyard development grid, verified depth alignment records, archive transfer hashes, per-setting metrics, grouped CSV and cost-quality figures. Read `docs/PILOT_RESULTS.md` for scope and limitations.

The first two records are setup/feasibility evidence. The pilot measures sparse query-depth and relative-pose quality on two development scenes; it is not held-out or full-surface evaluation. Absolute data paths and dense predictions remain in ignored local output directories. Records identify metric conventions, source/checkpoint revisions, timing scope and failures.
