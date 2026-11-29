# More Views or More Pixels?

**Scene-dependent compute allocation for frozen VGGT**

CMU 16-825 Learning for 3D Vision · Fall 2026

Junchi Fan and Chenzhe Zhang

We study whether a fixed inference budget should be spent on more viewpoints or higher input resolution, and whether this choice depends on the scene. Eight views are not a prescribed target; higher resolution is not assumed to be better.

**Status:** revised development evaluation completed on Linux / RTX 4060 Laptop 8GB: **71 valid geometry results + 1 OOM across 72 settings**, including detail controls. A uniform head-tap cache patch preserves all 44 previously valid native predictions bitwise and enables larger input sets. Pose AUC matches the released VGGT evaluation code; 24 local tests and a real partial-run/resume check passed. **Formal six-scene inference has not started.** See the [preflight results](docs/PREFLIGHT_RESULTS.md), [frozen protocol](docs/FORMAL_PROTOCOL.md) and [decision record](docs/DECISIONS_PENDING.md). The [old pilot](docs/PILOT_RESULTS.md) retains its original implementation and timing scope.

## Start here

- **This computer:** [simple formal start/resume instructions](docs/RUN_FORMAL_ZH.md). `Run-Formal.cmd` only checks; `Run-Formal.cmd run` explicitly starts.
- [Research setup, hypotheses, milestones and team tasks](docs/EXPERIMENT_SETUP.md)
- [Literature and measured feasibility](proposal/VIEW_RESOLUTION_FEASIBILITY.md)
- [Dataset preparation and ETH3D depth alignment](docs/DATA.md)
- [Measured development results](docs/PILOT_RESULTS.md) and [fixed-canvas detail control](docs/DETAIL_CONTROL.md)
- [Linux installation and existing WSL environment](docs/LINUX_SETUP.md)
- [Current proposal PDF](proposal/main.pdf) and [LaTeX source](proposal/main.tex)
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
configs/       Declared grid, smoke configuration and proposed scene split
vggt_budget/   Manifest import, deterministic plans, CUDA runner and metrics
scripts/       Bootstrap, verified ETH3D preparation, controls and analysis
tests/         Geometry, pixel mapping, depth-scale and sampling checks
docs/          Research protocol, data and Linux setup
proposal/      Current proposal, literature review and archived directions
results/       Small curated measurements and scientific figures
pilot/         Earlier RobustVGGT reproduction and capacity probes
data/          Local data/manifests (ignored)
external/      Downloaded upstream source (ignored)
checkpoints/   Downloaded weights (ignored)
outputs/       Raw outputs (ignored)
```

CPU CI checks experiment contracts; GPU inference is checked locally. No paid service or automatic full benchmark is configured.

The earlier capacity probe ran seven configurations, including 14×336×336 (1.75s, 6.09GiB allocated) and 4×518×518 (1.15s, 5.51GiB), with one warmup and three measurements. Its allocator cap was 6.25GiB. Timing excluded loading/preprocessing, and images had no geometry GT; see the feasibility report for limitations.

Work on topic branches and review changes through pull requests. Commit code/configurations and small aggregate records; keep datasets, credentials, weights and dense predictions local. Record AI assistance and independently verify implementation and conclusions; see [AI_USE.md](AI_USE.md).
