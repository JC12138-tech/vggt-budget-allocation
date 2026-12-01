# Curated measurements

## Current common-start experiment and poster

[common_start_v1/README.md](common_start_v1/README.md): 108 fresh evaluation
settings and 6 development settings, all successful; 38 bitwise-identical
baseline anchors. Compare 4x336 → 9x336 / 4x504 and 8x336 → 18x336 / 8x504 at
equal added image patch tokens. Mean error reductions are 13.1% vs 36.9% and
34.4% vs 58.0%. Actual forward time is supplementary. Includes all scene-level
exceptions, alternate aggregations and leave-one-scene-out checks.

[poster_v5/README.md](poster_v5/README.md) is the current poster. The old budget
curves and v4 poster are archived, not deleted or represented as this new contrast.

| Use | Location |
|---|---|
| Current primary experiment | [common_start_v1](common_start_v1/README.md) |
| Current print-ready poster | [poster_v5 PDF](poster_v5/vggt_research_poster_v5.pdf) |
| Historical budget/depth/3D studies | [formal_v1](formal_v1/README.md), [extension_v1](extension_v1/README.md), [chamfer_v1](chamfer_v1/README.md) |
| Archived mechanism diagnostics; no established cause | [mechanism_v1](mechanism_v1/README.md), [view_information_v1](view_information_v1/README.md) |
| Superseded poster/figure drafts | [poster_v2](poster_v2/README.md), [poster_v3](poster_v3/README.md), [poster_v4](poster_v4/README.md), [figure_drafts_v3](figure_drafts_v3/README.md) |

## Archived additional-image information diagnostic

[view_information_v1/README.md](view_information_v1/README.md): fixed-size detail
recovery with GT-assisted registration. Synthetic controls worked but real-photo
recovery failed. This does not establish why resolution is more cost-effective
in VGGT and is excluded from the poster and main causal argument. Original
records are preserved. See [candidate explanations](../docs/BUDGET_MECHANISM_HYPOTHESES_ZH.md).
The old detail/resize/grid mechanism experiment is also archived and excluded.

## Common-query 3D evaluation

[chamfer_v1/README.md](chamfer_v1/README.md): 394 saved predictions rescored with joint-aligned Chamfer, plus 37 preserved OOM records. Includes original/expanded budget grids, Chamfer fixed/oracle choices, count curves and detail controls. [Chinese findings](../docs/CHAMFER_RESULTS_ZH.md). This is post-hoc visible-query geometry, not full-scene completeness; original depth/pose reports remain below.

## Completed view-count and budget extension

[extension_v1/README.md](extension_v1/README.md): 16/24/32 views and 8/10-second budgets, completed 2026-12-01. Contains 153 new settings (123 valid, 30 OOM), 16 bitwise-identical repeated anchors, original-versus-expanded comparisons, count curves and timing sensitivity. This reuses the existing scenes as a post-hoc extension; original formal results below remain unchanged. [Chinese interpretation](../docs/EXTENSION_RESULTS_ZH.md).

## Original formal results (archived budget study)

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
