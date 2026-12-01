# Common-query 3D Chamfer evaluation

This is the 2026-12-01 user-authorized **post-hoc metric extension** of the frozen VGGT study. It uses saved predictions; no GPU inference or model training is needed. Original depth, pose, runtime and OOM records remain unchanged.

**Completed:** 431 records, including 394 successful scores and 37 original OOMs; 329.90 seconds of CPU scoring sessions. All 32 tests and the original/extension/Chamfer publication audits pass. All three PDF figures were rendered and visually inspected.

The primary score is **Overall = (Accuracy + Completeness)/2**, with unsquared Euclidean distances in the original GT coordinate units. Lower is better. A single positive-scale Umeyama similarity aligns the pooled three-query prediction to GT; every configuration uses the same valid target pixels. **This is common-query visible geometry, not full-scene surface completeness or an official ETH3D leaderboard result.**

[Evaluation protocol](../../docs/CHAMFER_PROTOCOL.md) · [Chinese findings](../../docs/CHAMFER_RESULTS_ZH.md) · [generated report](report.md)

## Main figures

![Budget and 3D geometry](budget_chamfer.png)

[Budget figure PDF](budget_chamfer.pdf). Original and expanded grids are separate and share the vertical scale. Budgets constrain saved median camera+depth forward time; evaluation CPU time is separate. A larger budget is not a hard runtime guarantee.

![View count and 3D geometry](view_count_chamfer.png)

[View-count PDF](view_count_chamfer.pdf). Mean seed slots, not independent scene repeats. Unavailable and OOM points are omitted, not assigned zero error.

![Matched detail and size contrasts](detail_chamfer.png)

[Detail-control PDF](detail_chamfer.pdf). Negative change favors the intervention. Left: same source detail, larger input; right: same 518 canvas, less source detail. These controls use four matched input views, not equal computation.

## Data index

| File | Contents |
| --- | --- |
| [freeze.json](freeze.json) | Metric/config/code/input fingerprints frozen before prediction scoring; historical `not_scored` status |
| [inputs.json](inputs.json) | All 431 unique source records, source hashes and fixed GT sampling/cache fingerprints |
| [measurements.json](measurements.json) | 394 evaluated predictions and 37 preserved OOMs; component distances, alignment, point counts, prediction hashes and CPU time |
| [execution_provenance.json](execution_provenance.json) | Completion, elapsed CPU sessions and raw JSONL hash |
| [candidate_ids.json](candidate_ids.json) | Native candidates by grid/scene/seed; preserves reused subset IDs |
| [policy_choices.json](policy_choices.json) | 1,080 unchanged old choices plus 432 Chamfer-specific fixed/oracle choices |
| [policy_summary.csv](policy_summary.csv) / [JSON](policy_summary.json) | Scene-equal scores and coverage; primary and auxiliary metrics |
| [fixed_development_choices.json](fixed_development_choices.json) | Fixed configurations selected only using development Chamfer |
| [paired_scene_differences.json](paired_scene_differences.json) | Size-priority vs view-priority by scene and budget |
| [view_count_curves.csv](view_count_curves.csv) / [JSON](view_count_curves.json) | Expanded-grid count/size curves |
| [detail_controls.json](detail_controls.json) | All 36 logical matched detail/control slots |
| [detail_summary.csv](detail_summary.csv) / [JSON](detail_summary.json) | Paired scene counts and mean effects |
| [detail_condition_means.json](detail_condition_means.json) | Side-by-side depth/pose/3D means for all five matched input conditions |
| [best_count_comparison.json](best_count_comparison.json) | Descriptive test-GT count minima in original and expanded grids |
| [timing_sensitivity.json](timing_sensitivity.json) | Repeat extrema and original-cost anchor-factor scenarios |

`fixed_depth` and `oracle_depth` retain the old depth-selected IDs. `fixed_chamfer` uses only development data. `oracle_chamfer` uses test GT as a descriptive analysis bound, not a deployable method. View-priority, size-priority and all-view selections are unchanged. Pipes has 14 images, so large numeric counts cannot become universal fixed development configurations under the existing rule.

Nearest-neighbor geometry can match a point to a different surface point. Mean same-pixel 3D correspondence error is therefore retained as an auxiliary diagnostic. The primary score is not scene-size-normalized; `normalized_overall` divides by the GT point set's RMS radius and is a separate diagnostic. Masks, point density, alignment and scope must accompany any reported numbers. GT depth is sampled on the same common grid as the depth study, not a uniformly sampled full surface.

## Reproduce

The prepared Linux environment already has SciPy 1.15.3. For a fresh environment, install `pip install -e '.[evaluation]'`. From the project root:

```bash
PYTHONPATH=.linux-deps:.data-deps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/junchif/miniconda3/envs/learning3d/bin/python scripts/evaluate_chamfer.py prepare
PYTHONPATH=.linux-deps:.data-deps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/junchif/miniconda3/envs/learning3d/bin/python scripts/evaluate_chamfer.py run
PYTHONPATH=.linux-deps:.data-deps OPENBLAS_NUM_THREADS=1 /home/junchif/miniconda3/envs/learning3d/bin/python scripts/analyze_chamfer.py
python scripts/check_chamfer_results.py
```

Scoring requires the original local source plans, saved NPZ predictions, transforms and aligned query GT. `prepare` verifies an existing freeze instead of overwriting it; `run` resumes completed rows and enforces a process lock. Dense GT caches and raw evaluator outputs remain local under `outputs/chamfer_v1`. The publication audit only needs shared repository files, with no GPU/data dependency.
