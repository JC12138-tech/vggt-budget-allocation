# Fixed-canvas detail control

This was specified in the initial setup and follows the type of diagnostic discussed by [ReDT](https://arxiv.org/abs/2610.25517). The control is now complete on six held-out scenes; see [formal interpretation](FORMAL_RESULTS_ZH.md) and [per-scene contrasts](../results/formal_v1/detail_size_analysis.json). It is a diagnostic, not a proposed faster inference method. The capacity discussion and commands below describe the historical development run.

For the exact same four images and order in each of seeds 0/1/2, compare:

1. Native RGB resized directly to a 224 or 336 canvas (existing pilot).
2. Native RGB reduced to longest edge 224 or 336, then enlarged to a 518 canvas.
3. Native RGB resized directly to a 518 canvas (existing pilot).

All resizing is bicubic, preserves the original field of view/aspect ratio and applies white padding only at the final canvas. The extra resize is applied to image content, not to padded borders. Geometry and the common query GT mask stay unchanged. There is no JPEG intermediate.

The comparison between (2) and (3) removes detail at fixed model input size. The comparison between (1) and (2) changes the input grid/computation while starting from the same low-detail image. Interpolation still changes pixels, so this does not isolate one internal network mechanism or prove a training-distribution explanation. A gain after enlargement cannot be attributed to newly observed scene detail.

Only N=4 at 518 fit the cap in the old all-layer-cache pilot implementation. The formal run uses the uniformly applied, verified head-tap cache patch. The historical pilot used all three predeclared subsets, plus a native seed-0 repeat per scene to check unchanged outputs; both repeats were bitwise identical. These checks are archived separately from formal evaluation.

```bash
python scripts/run_detail_controls.py
python scripts/analyze_detail_controls.py
```

Each condition runs in a fresh CUDA process. Completed groups may be reused only when the plan hash matches. Raw controls are under `outputs/detail_controls_v1/`; small paired results go to `results/pilot_20261128/`. The low-detail 518 condition has roughly the computation of native 518, not the computation of a 224/336 input. It must not be advertised as a low-budget quality improvement.
