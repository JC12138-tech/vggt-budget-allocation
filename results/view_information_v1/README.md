# Additional-image information diagnostic

**Archived diagnostic (2026-12-01): excluded from the poster and main causal
argument.** It does not identify why resolution is more cost-effective than
image count in VGGT. Original measurements and frozen sources are preserved.

Across six evaluation scenes, increasing image count from 4 to 16 reduced
matched-forward synthetic luminance MSE by 22.0%, but increased real-photo
robust-recovery MSE by 86.5%. These are image-recovery errors, not VGGT Chamfer.
The controls demonstrate recovery under the assumed image-formation model;
the real-photo result exposes a limitation of this diagnostic. It cannot
establish that real images contain no useful extra information, that VGGT
cannot exploit that information, or that resolution wins under equal compute.
No equal-budget image-count versus resolution comparison or VGGT internal
intervention was performed here. See [hypotheses and limits](../../docs/BUDGET_MECHANISM_HYPOTHESES_ZH.md).

[Protocol](../../docs/VIEW_INFORMATION_PROTOCOL.md) ·
[Runner](../../scripts/view_information.py) ·
[Analysis](../../scripts/analyze_view_information.py).

Input images stay at 336 pixels; seeded nested subsets reuse the existing VGGT
experiment. A separate CPU baseline recovers 672-grid luminance patches using
GT-assisted registration. It is an image-recovery diagnostic, not a new VGGT
model or an equal-budget competitor. Real photographs, robust fusion, and a
synthetic matched-forward positive control are reported separately.

The old resize/detail/grid intervention and the unrun query/context-quality
proposal are excluded from the current poster. Historical files are retained.

## Reproduce in the existing Linux environment

```bash
bash scripts/run_view_information.sh validate
bash scripts/run_view_information.sh prepare
bash scripts/run_view_information.sh development
bash scripts/run_view_information.sh freeze
bash scripts/run_view_information.sh evaluation
PYTHONPATH=.linux-deps:.data-deps OPENBLAS_NUM_THREADS=1 \
  /home/junchif/miniconda3/envs/learning3d/bin/python scripts/analyze_view_information.py
```

Preparation and freeze are one-time steps before evaluation; do not overwrite a
published freeze. Raw image/operator arrays stay in ignored `outputs/`.
