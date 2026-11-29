# Formal results: six held-out scenes

**Completed:** 206/206 configurations attempted, 200 valid, 6 OOM; elapsed inference sessions span 38.87 minutes. Every OOM is an all-view, 518-input configuration. The frozen experiment and source fingerprints match the saved run records.

![Formal results overview](overview.png)

Start with the [Chinese interpretation](../../docs/FORMAL_RESULTS_ZH.md) for the research questions, [generated report](report.md) for policy tables and paired comparisons, and [frozen protocol](../../docs/FORMAL_PROTOCOL.md) for definitions.

| File | Contents |
| --- | --- |
| [policy_summary.csv](policy_summary.csv), [JSON](policy_summary.json) | Budget-rule means and feasible-scene coverage |
| [policy_choices.json](policy_choices.json) | All 360 budget/method/seed slots with selected measurement IDs; shared IDs are not independent repeats |
| [paired_scene_differences.json](paired_scene_differences.json) | Differences from the frozen fixed rule on common feasible scenes |
| [measurements.json](measurements.json) | All 206 actual configurations, including failures, individual timing repeats, depth and pose metrics |
| [scene_configurations.csv](scene_configurations.csv), [JSON](scene_configurations.json) | Within-scene seed averages, with distinct-measurement counts |
| [detail_controls.json](detail_controls.json) | 36 logical matched detail-control seed slots, representing 32 unique control measurements |
| [detail_size_analysis.json](detail_size_analysis.json) | Fixed-input detail contrasts and same-detail input-size contrasts, including all six scenes |
| [timing_boundary_checks.json](timing_boundary_checks.json) | Repeat ranges crossing the declared budgets |
| [execution_provenance.json](execution_provenance.json) | Per-scene run metadata, raw-result hashes, frozen-plan checks and local prediction-file inventory |
| [overview.png](overview.png), [PDF](overview.pdf) | Budget allocation and average depth-control figure |
| [detail_scene_contrasts.png](detail_scene_contrasts.png), [PDF](detail_scene_contrasts.pdf) | Per-scene controls that expose differences hidden by averages |

All numerical results needed to inspect these comparisons are included here. Original ETH3D images/depth, the VGGT checkpoint and dense prediction arrays remain local in ignored directories. Their locations/sizes are inventoried; this publication audit verifies presence and sizes, not a fresh hash or reevaluation of every dense array.

The snapshot under `../preflight_20261129/` records the state **before** inference; its `not started` fields intentionally remain historical. The current completion record is `execution_provenance.json` here.

## Reproduce the reports

From the Linux environment with the original local outputs:

```bash
python scripts/analyze_formal.py
python scripts/package_formal_results.py
```

The original analyzer/runner and frozen plans are unchanged. Packaging does no inference and does not tune a new method on the held-out results. Code/config hashes are checked before packaging. Figures use saved measurements only.

These are six-scene, common-query depth/camera results. Profiling is offline; oracle uses test GT as an analysis bound. Enlarging a low-detail image costs approximately as much as a native image at the enlarged input size. Better depth error does not imply better camera poses or full-surface reconstruction.
