# Frozen formal protocol v1

This protocol is fixed using pipes/courtyard development evidence before held-out model inference. `results/preflight_20261129/freeze.json` records code/plan/config fingerprints, environment, fixed baselines and runtime estimates. The original pilot retains its original implementation and timing definitions.

## Questions and scope

Does the best view-count/resolution allocation change across scenes at a fixed measured forward-time budget? Are differences stable across sampled subsets? Does upsampling low-detail inputs explain part of the apparent high-resolution benefit?

The main result is a controlled depth/camera geometry study, including negative results. A learned selector is a conditional extension, outside this frozen run. Two development scenes are insufficient for learned cross-scene generalization. Any later selector needs a new development/validation plan and untouched evaluation data; these six scenes cannot become both tuning and final-test data.

## Fixed data and model

- Development: pipes, courtyard. Evaluation: office, terrace, relief, playground, delivery_area, electro. Exclude relief_2. All are ETH3D public training scenes; “held out” concerns this project's choices, not VGGT pretraining.
- Same three query images per scene, chosen by evenly spaced numeric image IDs; query cameras and GT pixels remain identical across all settings.
- Counts 4/8/12/all; square canvas 224/336/518 with aspect-preserving letterbox. Seeds 0/1/2 give nested context subsets shared across resolutions. All-view inputs use one fixed order and run once per resolution.
- Native grid: up to 30 distinct settings/scene. Diagnostic controls: 4 views, final canvas 518, source detail first reduced to 224 or 336 then enlarged, three matched seed slots. Identical subsets drawn by different seeds reuse one measurement; their source ID is retained in analysis. Actual frozen plans: office/relief 31 settings each; the other four scenes 36 each; **206 distinct settings total** (174 native + 32 controls).
- Fixed VGGT-1B checkpoint and pinned RobustVGGT source. FP32 weights, BF16 aggregator, FP32 camera/depth heads. All image outputs are computed; only common queries are scored. Point/track heads are disabled for every method.
- Uniform head-tap cache patch keeps only layers 4/11/17/23, following official VGGT's approach. Predictions must match the old implementation on all 44 previously successful native settings. Allocation cap stays 6.25GiB; stop if other GPU activity prevents that cap.

## Cost and quality

GPU-resident input to completed backbone + camera + depth/confidence GPU outputs defines `inference_seconds`. One warmup, three synchronized repeats, median for feasibility, min/max retained. Input transfer and CPU return are separate. `pipeline_seconds` = image decode/resize once + median(input transfer + forward + CPU return); it excludes loading, metrics and export. Runtime planning uses full wall time including repetitions and export.

Budgets are 0.5/1/2/4 seconds, calibrated only on development costs. Same implementation and heads for all settings. Execution order is deterministically shuffled with seed 20261129. OOM is infeasibility, not a quality penalty; invalid predictions/evaluation stop the run. Resume requires matching code/plan/patch provenance.

Primary quality: query-depth AbsRel. Auxiliary: delta1.25, pose AUC@5/@30, oriented rotation/translation diagnostics. Depth scale is `median(GT/pred)` across valid pixels of the three queries, then per-query errors are equally averaged. Compare geometry on a common longest-edge-518 grid. No per-image scale fitting or prediction-dependent GT masks.

AUC follows released VGGT: relative transform `T_i inverse(T_j)`, sign-ambiguous translation angle, max(rotation,translation), one-degree histogram cumulative mean. Values are fractions 0–1; not continuous trapezoidal AUC. Degenerate translation gets 90 degrees and is counted. The old oriented diagnostic remains separate. The official-code oracle matches both AUCs on all 44 archived valid settings.

These are standard metrics under a project-specific common-query protocol, not the official ETH3D surface benchmark. No claim about full-scene completeness/Chamfer or direct comparability to paper table scores.

## Allocation rules fixed before test quality

All selection uses the native grid; upsampling controls cannot become a competing method after seeing favorable test outcomes.

| Rule | Selection under each budget |
| --- | --- |
| More views | Largest feasible count, then largest resolution, then lower forward cost, then ID |
| More pixels | Largest feasible resolution, then largest count, then lower cost, then ID |
| All views | All-image configurations only; largest feasible resolution |
| Fixed | Lowest scene-equal mean development AbsRel among configurations feasible for every seed in both development scenes; ties: lower maximum development cost, then resolution/count label. Freeze `(requested count, resolution)` per budget. `all` remains scene-relative. No test fallback on budget violation. |
| Oracle | Lowest test AbsRel among feasible native configurations, ties by lower cost then ID; analysis bound only |

The first three rules use **offline measured per-scene forward costs** for benchmark feasibility. Exhaustive profiling overhead is explicitly excluded. These are benchmark allocation comparisons, not a free online selection mechanism. A deployable selector must pay its extra cost.

## Aggregation and interpretation

Average subset seed slots within scene, then weight scenes equally. Full-view outputs and coincident random subsets remain shared measurements, not independent repeats. Three seed slots do not create three independent scenes. Report all scenes, failures, budget violations and seed spread, including settings outside budgets.

Fixed-rule budget violations remain failures. Report coverage alongside conditional quality means; compare methods on common feasible scenes. Different covered-scene sets cannot establish superiority. Scene-level paired differences and oracle-to-fixed gaps are descriptive evidence with six scenes, not proof of broad generalization.

Timing boundary sensitivity is recorded separately: a configuration is flagged when its minimum repeat is within budget but its maximum exceeds it. The median remains the declared primary rule; do not treat near-threshold changes as stable speed advantages. Development results motivate reporting this check because 0.5/1/4-second boundaries are near some measured configurations.

Detail controls compare each seed to its matched native 4×518 result. Improvement after downsample/upsample supports model/input-grid sensitivity, not a unique internal cause. The control is credited to ReDT. Do not force a learned method if a uniform configuration dominates.

## Execution boundary

Data preparation, alignment validation, plan freezing and `check` do not run the model on evaluation scenes. Only explicit `run` starts formal inference. See [manual instructions](RUN_FORMAL_ZH.md). No paid compute or automatic scheduled run.
