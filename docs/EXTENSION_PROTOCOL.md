# View-count and time-budget extension v1

Authorized and started on 2026-11-30 (America/New_York), completed on 2026-12-01 at 00:35 EST. Status: **inference, analysis and publication audit complete**. Elapsed inference-run wall time: 54.82 minutes. The 169 attempts comprise 153 new settings (123 valid, 30 OOM) and 16 successful anchors. See the [result index](../results/extension_v1/README.md) and [Chinese interpretation](EXTENSION_RESULTS_ZH.md).

## Fixed extension

- Add N=16/24/32 at R=224/336/518, seeds 0/1/2, when each scene has enough distinct images.
- Keep the original checkpoint, implementation, precision, camera/depth heads, 6.25 GiB cap and three fixed query views. New context lists extend the original seed-specific N=12 prefix.
- Original development scenes: pipes (14 images; no new counts possible) and courtyard (38). Original six evaluation scenes are reused explicitly as a post-hoc extension, not a fresh untouched test set.
- 153 new configurations: 27 development + 126 evaluation. Repeat two original configurations per scene (4×336 and 8×518, seed 0) as 16 timing/geometry anchors. Total scheduled: 169 attempts.
- One warmup and three synchronized timings per setting, median full-forward cost; OOM remains an infeasible result. No 100+ image input, new resolution, CPU offload or learned selector is included.
- Original 0.5/1/2/4-second results remain immutable. Report the original grid at 8/10 seconds separately from the expanded grid at all six budgets, isolating the effect of wider budgets from denser sampling.
- Fixed baselines are selected using only development data with the existing `choose_fixed` rule. Pipes has only 14 images, so a universally applicable fixed numeric count cannot be 16/24/32; the scene-relative `all` setting remains a candidate.
- Report timing-anchor ratios and prediction agreement. Ratios outside [0.8,1.25] require investigation before combined-cost conclusions. Timing anchors are not additional quality seeds.

## Files and continuation

- Configuration: `configs/extension_v1.json`.
- Pre-run receipt: `results/extension_v1/freeze.json`; original source/measurement hashes, extension plan hashes and original-view nesting verified before launch.
- Plans/raw predictions/logs: `outputs/extension_v1/`.
- Current log: `outputs/extension_v1/logs/20261201T044013Z.log`.
- Running command uses the prepared Linux `learning3d` environment. No scheduler/automation was created.

From the project root in Linux:

```bash
PYTHONPATH=.linux-deps:.data-deps /home/junchif/miniconda3/envs/learning3d/bin/python scripts/extend_budget.py status
PYTHONPATH=.linux-deps:.data-deps /home/junchif/miniconda3/envs/learning3d/bin/python -u scripts/extend_budget.py run
```

`run` resumes the same frozen plan and preserves completed rows. The run is complete; no rerun is needed. The pre-launch estimate was 70–155 minutes; measured elapsed time was 54.82 minutes.

`scripts/analyze_extension.py` has analyzed all completed data. All 16 anchor predictions are bitwise identical to the original arrays; median timing ratios span 0.971–1.155, within the predeclared review band. All 360 original policy selections reproduce exactly. `python scripts/check_extension_results.py` audits the published measurements, hashes, frozen source, selections and aggregation without GPU/data dependencies. Timing sensitivity is reported separately from primary median-cost results. The pre-run freeze retains its historical pre-launch status.
