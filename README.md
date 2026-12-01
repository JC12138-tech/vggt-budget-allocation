# More Images or Higher Resolution?

**Image-token allocation from a shared starting point, with frozen VGGT**

CMU 16-825 Learning for 3D Vision · Fall 2026

Junchi Fan and Chenzhe Zhang

From the same initial images, should an equal increase in image patch tokens be spent on additional images or higher input resolution? We compare two starting configurations using the same three query regions and aligned Chamfer evaluation. Actual forward time is a supplement, not the main controlled variable.

**Current result: fresh common-start rerun completed.** All **108 evaluation settings + 6 development checks** succeeded. The 38 repeated baseline settings reproduce the original prediction arrays bitwise. These are previously examined ETH3D scenes, not a new held-out benchmark.

| Shared start | Add images: mean Chamfer reduction | Raise resolution: mean Chamfer reduction |
|---|---:|---:|
| 4 images × 336 px | 9 × 336: **13.1%** | 4 × 504: **36.9%** |
| 8 images × 336 px | 18 × 336: **34.4%** | 8 × 504: **58.0%** |

Each pair adds the same image patch tokens (2,880 or 5,760). Reductions use the shared six-scene baseline mean. Higher resolution has lower endpoint error in 5/6 scene means for the 4-image start (relief is the exception), and 6/6 for the 8-image start. Its measured forward time is 1.1% and 2.2% longer on average; no speedup or strict runtime-equivalence claim is made. [Chinese findings](docs/COMMON_START_RESULTS_ZH.md) · [all records and figures](results/common_start_v1/README.md).

**Latest complete project:** [`main`](https://github.com/JC12138-tech/vggt-budget-allocation). [PR #1](https://github.com/JC12138-tech/vggt-budget-allocation/pull/1) records the experiment and poster integration.

**Poster:** [print PDF](results/poster_v5/vggt_research_poster_v5.pdf) · [editable SVG](results/poster_v5/vggt_research_poster_v5.svg) · [full preview](results/poster_v5/vggt_research_poster_v5.png).

![Current common-start reconstruction results](results/common_start_v1/common_start_comparison.png)

**Mechanism status (2026-12-01):** [candidate explanations and evidence limits](docs/BUDGET_MECHANISM_HYPOTHESES_ZH.md). Model-specific behavior, geometric measurement precision and correlated observations remain unconfirmed hypotheses. The [additional-image recovery diagnostic](results/view_information_v1/README.md) is archived: its real-photo baseline failed, and it does not identify the cause of the equal-budget VGGT result. It and the earlier [detail/resize/grid experiment](results/mechanism_v1/README.md) are excluded from the poster. The proposed query/context-quality experiment remains cancelled.

**Archived budget studies:** the original [depth/pose evaluation](results/formal_v1/README.md), [count/time extension](results/extension_v1/README.md) and [394-prediction Chamfer rescore](results/chamfer_v1/README.md) remain unchanged. Their time-cap policy curves answer a different allocation question and no longer appear in the main poster.

## Start here

- **Research poster:** [v5 common-start poster](results/poster_v5/README.md): one main gains chart, matched real 3D reconstructions, a small timing supplement and three unconfirmed hypotheses. v4 is archived; v2/v3 remain withdrawn. [Final-report mechanism plan](docs/FINAL_REPORT_PLAN_ZH.md). The [query/context proposal](docs/NEXT_MECHANISM_STEP_ZH.md) remains cancelled.
- **Current results:** [Chinese explanation](docs/COMMON_START_RESULTS_ZH.md) · [raw records and analysis](results/common_start_v1/README.md) · [paired scene results](results/common_start_v1/paired_scene_results.csv)
- **Poster visuals and real 3D outputs:** [six-scene point clouds, matched depth/error panels and offline viewer instructions](results/poster_visuals/README.md)
- **Current reproducibility:** [frozen common-start protocol](docs/COMMON_START_PROTOCOL.md) · [validation](results/common_start_v1/validation.json). `python scripts/check_common_start_results.py` audits the shared records on a fresh checkout without GPU access. The shell run/analysis wrappers target the author's existing Linux environment and require local data, saved predictions and manifests; they are not a fresh-clone setup command.
- **This computer:** [status/start/resume instructions](docs/RUN_FORMAL_ZH.md). The run is complete; no rerun is needed to read results.
- [Original setup and milestone history](docs/EXPERIMENT_SETUP.md); use the [common-start protocol](docs/COMMON_START_PROTOCOL.md) for the current experiment.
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

## Original budget experiment contract (archived design)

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
