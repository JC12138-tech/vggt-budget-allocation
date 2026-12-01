# More Images or Higher Resolution?

**Scene-dependent compute allocation for frozen VGGT**

CMU 16-825 Learning for 3D Vision · Fall 2026

Junchi Fan and Chenzhe Zhang

We study whether a fixed inference budget should be spent on more images or higher input resolution, and whether this choice depends on the scene. Eight images are not a prescribed target; higher resolution is not assumed to be better.

**Status: formal evaluation completed.** Six held-out ETH3D scenes, **206 configurations: 200 valid + 6 OOM**, elapsed **38.87 minutes** on Linux / RTX 4060 Laptop 8GB. All six OOMs are all-view inputs at 518. The [publication audit](results/formal_v1/execution_provenance.json) confirms matching frozen source/plan fingerprints, complete measurements, fixed GT masks and saved prediction files.

The latest work is on `experiment/eth3d-pilot` in [PR #1](https://github.com/JC12138-tech/vggt-budget-allocation/pull/1), pending teammate review before merge to `main`.

**Mechanism study completed (2026-12-01):** 192 new inference comparisons, all successful, with 24 bitwise-identical original anchors. At fixed 504 input, native detail lowers mean Chamfer by **37.1%** versus upsampled 336-detail images, improving all six scene averages. Upsampling alone gives no mean improvement; feature-grid and decoder-only interventions do not reliably reproduce the native-detail benefit. Under equal image-patch-token counts, 4×504 improves mean error by **27.4%** over 9×336 (5/6 scenes; **3.3% longer measured time**). [Chinese findings and limits](docs/MECHANISM_RESULTS_ZH.md) · [all comparisons and poster figures](results/mechanism_v1/README.md) · [papers and frozen protocol](docs/MECHANISM_PROTOCOL.md). This is a post-hoc study of previously examined scenes, with no model retraining or unique training-cause claim.

**New 3D evaluation (2026-12-01):** saved predictions rescored with aligned common-query Chamfer: **394 predictions + 37 preserved OOM records**. Size-priority retains lower mean Chamfer under the median-cost rule, with low-budget exceptions. At 518, 16 views improve all six scenes over 12 views. Reducing source detail can improve depth while worsening 3D geometry. [Chinese findings](docs/CHAMFER_RESULTS_ZH.md) · [complete 3D results](results/chamfer_v1/README.md). This is post-hoc common-query geometry, not full-scene completeness; the following original findings concern depth.

**Findings:** larger-input allocation has lower mean depth error than maximal-view allocation at all four budgets. With four matched views, enlarging the same 224/336-detail image to 518 improves depth in all six scenes. Removing detail at fixed 518 helps 5/6 scenes at detail 336, but only 1/6 at detail 224. Camera scores do not improve uniformly. See the [Chinese interpretation and limits](docs/FORMAL_RESULTS_ZH.md).

![Formal results overview](results/formal_v1/overview.png)

## Start here

- **Research poster v2:** [36 x 27 inch print PDF, editable SVG and preview](results/poster_v2/README.md), reorganized around the research question, experiment design, budget results and detail/size controls. [Issue log and layout references](docs/POSTER_V2_REVIEW_ZH.md). The [v1 poster](results/poster_v1/README.md) is archived. [Next research step](docs/NEXT_MECHANISM_STEP_ZH.md) is separate and has not been run.
- **Results:** [Chinese explanation](docs/FORMAL_RESULTS_ZH.md) · [complete results index](results/formal_v1/README.md) · [budget CSV](results/formal_v1/policy_summary.csv) · [generated report](results/formal_v1/report.md)
- **Poster visuals and real 3D outputs:** [six-scene point clouds, matched depth/error panels and offline viewer instructions](results/poster_visuals/README.md)
- **Reproducibility:** [frozen protocol](docs/FORMAL_PROTOCOL.md) · [execution provenance](results/formal_v1/execution_provenance.json) · [decision record](docs/DECISIONS_PENDING.md)
- **This computer:** [status/start/resume instructions](docs/RUN_FORMAL_ZH.md). The run is complete; no rerun is needed to read results.
- [Research setup, hypotheses, milestones and team tasks](docs/EXPERIMENT_SETUP.md)
- **Completed extension (2026-12-01):** [16/24/32 views and 8/10-second results](docs/EXTENSION_RESULTS_ZH.md) · [plots and all 169 records](results/extension_v1/README.md) · [protocol](docs/EXTENSION_PROTOCOL.md). 153 new settings: 123 valid + 30 OOM; 16 repeated anchors match original predictions bitwise. [100+ views and other future work](docs/FUTURE_WORK.md) remain unstarted.
- [Literature and measured feasibility](proposal/VIEW_RESOLUTION_FEASIBILITY.md)
- [Dataset preparation and ETH3D depth alignment](docs/DATA.md)
- [Measured development results](docs/PILOT_RESULTS.md) and [fixed-canvas detail control](docs/DETAIL_CONTROL.md)
- [Linux installation and existing WSL environment](docs/LINUX_SETUP.md)
- [Pre-experiment proposal PDF](proposal/main.pdf) and [LaTeX source](proposal/main.tex); measured findings are in the results report above
- [Collaboration workflow](CONTRIBUTING.md)

## Quick start — Linux + NVIDIA GPU

Python 3.10 is tested. Install PyTorch separately to choose its CUDA wheel:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e '.[inference,data]'
python scripts/bootstrap.py --weights
python -m vggt_budget doctor
python -m unittest discover -s tests -v
```

The bootstrap downloads pinned upstream source and the ~5GB checkpoint if absent. Source, weights and data stay outside Git. See [third-party notices](THIRD_PARTY.md).

Run the bounded software check (four demo images, no geometry GT):

```bash
python -m vggt_budget demo-manifest --output data/manifests/demo.json
python -m vggt_budget plan --manifest data/manifests/demo.json --config configs/smoke.json --output outputs/plans/demo.json
python -m vggt_budget run --plan outputs/plans/demo.json --output outputs/demo-smoke --limit 1
python -m vggt_budget summarize outputs/demo-smoke/results.jsonl --output outputs/demo-smoke/summary.csv
```

Use a new output directory or explicitly pass `--resume` for the identical plan and code. The runner preserves completed settings and rejects changed provenance. A successful demo proves software operation, not reconstruction accuracy.

## Experiment contract

1. Freeze checkpoint, precision, implementation and output heads.
2. Retain the same three query images in every configuration.
3. Use nested context subsets, identical across input resolutions.
4. Resize directly from native RGB, preserve field of view and record pixel transforms.
5. Measure actual time/memory, including preprocessing and future policy overhead.
6. Compare against feasible all-view settings and the best development-set fixed configuration.
7. Reserve ground truth for evaluation, never for test-time selection.
8. Report OOM as infeasibility, missing GT as missing, and negative results honestly.

Initial grid: long edge **224 / 336 / 518**, **4 / 8 / 12 / all** views, seeds **0 / 1 / 2**. The runner uses a square letterbox canvas. Here 518 is a relatively higher resolution, not HD/2K reconstruction.

## Layout

```text
configs/       Declared grid, smoke configuration and frozen scene split
vggt_budget/   Manifest import, deterministic plans, CUDA runner and metrics
scripts/       Bootstrap, verified ETH3D preparation, controls and analysis
tests/         Geometry, pixel mapping, depth-scale and sampling checks
docs/          Research protocol, data and Linux setup
proposal/      Current proposal, literature review and archived directions
results/       Formal results, execution records, figures and archived development evidence
pilot/         Earlier RobustVGGT reproduction and capacity probes
data/          Local data/manifests (ignored)
external/      Downloaded upstream source (ignored)
checkpoints/   Downloaded weights (ignored)
outputs/       Raw outputs (ignored)
```

CPU CI checks experiment contracts; GPU inference is checked locally. No paid service or automatic full benchmark is configured.

The preflight cache fix preserved all 44 prior successful native predictions bitwise; pose AUC was checked against released VGGT code. The 24-test Linux suite and real resume checks passed before formal inference. Historical [pilot](docs/PILOT_RESULTS.md) and [preflight](docs/PREFLIGHT_RESULTS.md) records retain their original time/capacity definitions; their earlier status fields are not the current run status.

The earlier capacity probe ran seven configurations, including 14×336×336 (1.75s, 6.09GiB allocated) and 4×518×518 (1.15s, 5.51GiB), with one warmup and three measurements. Its allocator cap was 6.25GiB. Timing excluded loading/preprocessing, and images had no geometry GT; see the feasibility report for limitations.

Work on topic branches and review changes through pull requests. Commit code/configurations and small aggregate records; keep datasets, credentials, weights and dense predictions local. Record AI assistance and independently verify implementation and conclusions; see [AI_USE.md](AI_USE.md).
