# View-count and budget extension — completed

Completed 2026-12-01, 00:35 EST (05:35 UTC), **54.82 minutes** elapsed. This is a post-hoc extension on the existing development/evaluation split, not a fresh held-out test. Original formal results and frozen source remain unchanged.

- 153 new settings: **123 valid + 30 OOM**; development 27, evaluation 126.
- 16 repeated timing anchors: all valid, predicted arrays bitwise identical to originals.
- New N=16/24/32 where enough images exist; unchanged R=224/336/518, seeds 0/1/2, queries, checkpoint, precision, implementation and 6.25 GiB cap.
- All new OOMs occur at N=24/32, R=518. N=16, R=518 succeeds in all seven eligible scenes. Pipes has only 14 images and supplies anchors only.
- Separate original-grid and expanded-grid analyses at 0.5/1/2/4/8/10 seconds; anchors excluded from quality aggregation and policy choices.

[Chinese interpretation and limits](../../docs/EXTENSION_RESULTS_ZH.md) · [protocol](../../docs/EXTENSION_PROTOCOL.md)

## Figures

![Original versus expanded budget grid](budget_extension.png)

[Budget PDF](budget_extension.pdf): common vertical scale. Lower query-depth AbsRel is better. These are budget ceilings on median full forward time, not equal observed runtimes or hard deadlines.

![View-count curves](view_count_curves.png)

[View-count PDF](view_count_curves.pdf): mean over three seed slots; an all-view setting is one physical measurement reused across slots. Missing high-resolution points are infeasible, not zero error. Lines describe this count grid and do not establish a causal mechanism.

## Data and verification

| File | Content |
| --- | --- |
| [measurements.json](measurements.json) | All 169 raw records, including 16 anchors; role lists separate new settings and anchors |
| [execution_provenance.json](execution_provenance.json) | Raw hashes, completed metadata, elapsed time, masks and source inventory |
| [freeze.json](freeze.json) | Immutable pre-run receipt; its pre-launch status is historical |
| [timing_anchors.json](timing_anchors.json) | Prediction agreement and new/old timing ratios |
| [policy_summary.csv](policy_summary.csv) / [JSON](policy_summary.json) | Scene-equal summary, coverage, depth, camera and timing |
| [policy_choices.json](policy_choices.json) | 1,080 grid/budget/scene/seed/policy slots |
| [fixed_development_choices.json](fixed_development_choices.json) | Fixed baselines chosen only on development scenes |
| [paired_scene_differences.json](paired_scene_differences.json) | Paired scene-level allocation comparisons |
| [view_count_curves.csv](view_count_curves.csv) / [JSON](view_count_curves.json) | Count/size curves and OOM slots |
| [best_count_comparison.json](best_count_comparison.json) | Descriptive test-GT best counts, not an online method |
| [timing_boundary_checks.json](timing_boundary_checks.json) | Min/median/max repeat feasibility |
| [timing_sensitivity.json](timing_sensitivity.json) | Repeat extrema and anchor-factor selection sensitivity |
| [report.md](report.md) | Generated tables |

Raw RGB, weights and dense predictions stay local. Original measurements remain in `results/formal_v1` and `results/preflight_20261129`. Run `python scripts/check_extension_results.py` without CUDA/data to audit record hashes, frozen source, feasible choices and aggregation. The original 360 policy selections reproduce exactly. All 24 existing Linux tests and both publication audits pass; both new PDF figures were rendered and visually inspected.

Regenerate the analysis on the prepared Linux environment using `PYTHONPATH=.linux-deps:.data-deps /home/junchif/miniconda3/envs/learning3d/bin/python scripts/analyze_extension.py`; this requires the original local measurements and saved prediction files, but no GPU inference.
