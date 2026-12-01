# Core result figures for visual review

**Archived figure drafts.** The current poster and main results are
[poster_v5](../poster_v5/README.md) and [common_start_v1](../common_start_v1/README.md).

**2026-12-01 update:** Figure 02 (detail/resize mechanism) is withdrawn from the
poster at the user's request. Figure 01 (budget result) remains relevant.

These are two figure drafts, not a new poster version. Poster v2 and all frozen experiment files remain unchanged. No model inference or training was performed.

1. **[Budget result](01_budget_gain.png)**: percent reduction of six-scene mean Chamfer for resolution-priority versus image-count-priority under each time limit. The bars replace the indirect comparison of two curves. The right-hand office example compares the saved 4-second choices: 26 images at 336 and 8 at 518. Same budget cap does not imply the same actual inference time.
2. **[Detail control](02_detail_control.png)**: three conditions distinguish input resizing from new source detail. The six-scene mean scores are 0.866897, 0.869348 and 0.546745. The 37.1% reduction compares native detail with upsampled low detail at fixed 504 input. The office example is separately labeled and has its own scene-level scores.

Each figure also has an editable SVG and a vector PDF alongside the PNG. The [builder](../../scripts/build_core_figures_v3.py) reads existing results and predictions only. Use the Linux `learning3d` environment with `PYTHONPATH=.linux-deps:.data-deps`; `--figures-only` reuses existing rendered assets.

## Geometry display

- All figure point clouds show the same first query of office, seed 0, sampled at the same 518-long-edge grid. The numerical scores still evaluate all three frozen common queries.
- Apply the same pooled Sim(3) evaluation procedure to each prediction, then use the first GT camera as the common display coordinate frame. All panels use the same camera, physical scale, framing and source RGB colors.
- Dense illustrations include pixels without GT. Quantitative evaluation retains the original GT-valid mask, uses every valid sampled point and performs no quality filtering. All five recomputed scores match their recorded values to numerical precision.
- The framing is the joint 1st–99th projected-percentile extent over the five displayed conditions. This is display clipping only; no point-cloud cleanup, mesh fitting, generative enhancement or metric filtering is performed.
- Office continues the earlier poster illustration. It is a single example, not a representative average, and does not replace the six-scene quantitative result.

[Figure numbers and source hashes](figure_data.json) · [geometry provenance](geometry_provenance.json).

ETH3D imagery and derived image assets retain [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) attribution. Stage-specific token experiments and other secondary findings are intentionally omitted from these two figures.
