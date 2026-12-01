# Common-start image-token allocation experiment

Protocol written before new inference. User-approved focus: compare the error
reduction from a common starting configuration. Runtime is supplementary; the
old time-cap policy curves leave the main poster but remain archived.

## Design

| Common start | Add images only | Increase resolution only | Added patch tokens per arm |
|---|---|---|---:|
| 4 images, 336 px | 9 images, 336 px | 4 images, 504 px | 2,880 |
| 8 images, 336 px | 18 images, 336 px | 8 images, 504 px | 5,760 |

Token count is N*(R/14)^2 on the square letterboxed canvas, including padding.
Both endpoints have 2.25 times the baseline patch-token count: 5,184 or 10,368.
Camera/register tokens (5 per image) are excluded. Equal patch tokens does not
mean equal FLOPs, elapsed time, or independent information. Frame attention
depends on N*P^2; global attention depends on (N*P)^2. Report actual runtime,
special-token totals and memory without assuming that either arm is faster.

The 4-image comparison repeats a contrast already explored in mechanism_v1.
It is not a new discovery or an independent held-out replication. The 8-image
comparison checks dependence on starting count; it does not establish behavior
for arbitrary counts. Do not pool the two token increments as if identical.

## Fixed variables and execution

- Use the original frozen VGGT checkpoint and unchanged formal inference driver.
  No training, feature intervention or low-detail upsampling. Derive both input
  resolutions from native photographs using the original letterbox pipeline.
- Same six previously examined ETH3D evaluation scenes. One development scene,
  courtyard (38 candidate images), seed 0, verifies all six configurations.
  Pipes is omitted because it has fewer than 18 images.
- Evaluation seeds 0/1/2 define deterministic nested image subsets. First three
  query images and their order are fixed. Higher resolution retains exactly the
  baseline images; the extra-image arm appends images from the same shuffled
  context list. Retain repeated seed slots even when subsets coincide, and
  disclose that seeds are not independent scenes.
- Fresh inference for all 114 settings (6 development + 108 evaluation), with
  one warmup and five measured complete forward passes per setting. Randomize
  condition execution order within scene. Same original 6.25 GiB allocator cap,
  FP32 weights / BF16 aggregator / FP32 heads. No feature cache between forwards.
- Freeze config, protocol, driver and plans before inference. Development must
  pass before evaluation. OOM/invalid outputs block complete-case claims; do not
  silently drop scenes or change configurations after seeing their scores.
- Repeated 336 px baselines must match saved original prediction arrays bitwise
  for the same input IDs, and their Chamfer scores must agree. Keep raw timing
  samples and new predictions separate from all previous experimental outputs.

## Evaluation and presentation

Use the unchanged common-query Chamfer evaluator: same GT-supported pixels in
the same three queries, resampled to the original 518-long-edge evaluation grid;
one pooled Sim(3), no ICP or outlier trimming; mean of unsquared predicted-to-GT
and GT-to-predicted nearest-neighbor distances. This measures shared visible
geometry, not whole-scene coverage. Keep raw GT units and scene-normalized scores.

For each starting count, average three seed slots within each scene, then weight
the six scenes equally. The primary figure shows percentage error reduction
relative to the shared baseline mean: 100*(1 - endpoint_mean / baseline_mean).
Also publish absolute errors, paired per-scene reductions (a different
aggregation), all exceptions, and leave-one-scene-out sensitivity. The two arms
in a pair always share the same denominator. Do not treat seed slots as 18
independent scenes or hide unfavorable configurations.

Supplement: mean of each configuration's median forward time (five repeats),
per-scene paired time ratios, peak memory and timing range. No claim of runtime
equivalence without an equivalence test; no claimed speedup from expectation.

Before inference, choose office / seed 0 / 8-image baseline for qualitative
display, continuing the earlier office illustration. Re-render all three
conditions from this experiment using identical GT-defined camera, display
bounds and error scale; do not reuse the old 26x336 versus 8x518 comparison.
Retain poor or visually subtle results rather than select a favorable scene.

The conclusion is restricted to these settings, scenes, checkpoint and metric.
Allocation differences do not establish why resolution or extra images help.
Keep the three proposed mechanisms as explicitly unconfirmed hypotheses.
