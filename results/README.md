# Curated measurements

## Common-query 3D evaluation

[chamfer_v1/README.md](chamfer_v1/README.md): 394 saved predictions rescored with joint-aligned Chamfer, plus 37 preserved OOM records. Includes original/expanded budget grids, Chamfer fixed/oracle choices, count curves and detail controls. [Chinese findings](../docs/CHAMFER_RESULTS_ZH.md). This is post-hoc visible-query geometry, not full-scene completeness; original depth/pose reports remain below.

## Completed view-count and budget extension

[extension_v1/README.md](extension_v1/README.md): 16/24/32 views and 8/10-second budgets, completed 2026-12-01. Contains 153 new settings (123 valid, 30 OOM), 16 bitwise-identical repeated anchors, original-versus-expanded comparisons, count curves and timing sensitivity. This reuses the existing scenes as a post-hoc extension; original formal results below remain unchanged. [Chinese interpretation](../docs/EXTENSION_RESULTS_ZH.md).

## Current formal results

**Start here: [formal_v1/README.md](formal_v1/README.md).** The six-scene evaluation completed 206 configurations (200 valid, 6 OOM) in 38.87 minutes. It includes all per-setting numerical results, budget and scene tables, paired controls, figures, timing-boundary diagnostics and execution provenance.

- [Scientific answers in Chinese](../docs/FORMAL_RESULTS_ZH.md)
- [Main result table](formal_v1/policy_summary.csv)
- [Fixed-detail / fixed-input contrasts](formal_v1/detail_size_analysis.json)

## Earlier stages (archived evidence)

- `capacity_20261128.json`: bounded mixed-scene demo capacity sweep. Seven successful configurations, one OOM under a declared cap; no geometry ground truth.
- `setup_smoke_20261128.json`: one new-runner configuration on four demo images, plus environment/configuration and test counts. Geometry metrics are explicitly unavailable.

- `pilot_20261128/`: measured pipes/courtyard development grid, verified depth alignment records, archive transfer hashes, per-setting metrics, grouped CSV and cost-quality figures. Read `docs/PILOT_RESULTS.md` for scope and limitations.
- `preflight_20261129/`: revised development grid, numerical equivalence, official-AUC checks, frozen plans/budgets and data validation. Its `not started` fields are an immutable pre-launch snapshot; current completion is recorded in `formal_v1/execution_provenance.json`.

The first two records are setup/feasibility evidence. The pilot concerns two development scenes; the formal evaluation uses six project-held-out scenes. None is a full-surface evaluation. Large data, weights and dense predictions remain local; small metadata records may describe local paths for traceability. Records identify metric conventions, source/checkpoint revisions, timing scope and failures.
