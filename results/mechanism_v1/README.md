# VGGT input-size mechanism study

**Archived direction (2026-12-01): excluded from the current poster at the user's
request.** Original evidence is preserved. Current explanations are recorded as
[unconfirmed hypotheses](../../docs/BUDGET_MECHANISM_HYPOTHESES_ZH.md).

Completed 192 successful runs with 24 exact old-output anchors. The study follows
the literature review and frozen protocol; it does not retrain VGGT.

[Chinese results](../../docs/MECHANISM_RESULTS_ZH.md) · [numeric report](report.md) ·
[protocol and primary papers](../../docs/MECHANISM_PROTOCOL.md) ·
[plain-language rationale](../../docs/MECHANISM_RATIONALE_ZH.md) ·
[run/resume instructions](../../docs/MECHANISM_RUN_ZH.md)

![Primary detail-versus-sampling evidence](detail_vs_sampling.png)

[Vector PDF](detail_vs_sampling.pdf). Fixed-view image controls separate source
detail from input size; the matched-token comparison reports its actual runtime.

![Per-scene mechanism comparisons](mechanism_scene_matrix.png)

[Vector PDF](mechanism_scene_matrix.pdf). Numbers are ratios to each scene's
four-view 336 baseline, lower is better. E is image encoding and F is aggregation;
D=F except decoder_lift (E=F=336, D=504). Full definitions are in the protocol.

![Measured costs and descriptor probe](mechanism_cost_probe.png)

[Vector PDF](mechanism_cost_probe.pdf). Timings include image encoding, aggregation,
camera and depth heads, plus feature-grid interventions; exclude loading, transfers,
probes and scoring. Descriptor retrieval uses fixed GT-visible candidate points;
it is not the VGGT tracker or a measurement of attention correctness.

## Reproducible data

- `all_records.jsonl`: every complete raw measurement, score, probe and timing repeat.
- `measurements.csv`, `scene_means.csv`, `condition_summary.csv`: all conditions, both splits.
- `paired_scene_contrasts.csv`, `contrast_summary.csv`, `factor_interactions.csv`: all predeclared comparisons, scene signs and leave-one-scene-out ranges.
- `freeze.json`, `plans/`, `provenance.json`, `control_checks.json`: source/plan/output hashes, exact baseline checks and decoder-only camera checks.
- `probe_masks/`, `probe_mask_summary.json`: the common GT correspondences, their hashes, candidate counts and uniform-candidate chance rates.

Primary quality is the frozen common-query unsquared Chamfer protocol. This is
previously examined scene data, not a new untouched test split or full-surface
ETH3D benchmark. Seed slots are averaged within scene, then scenes equally;
coincident subsets are not independent examples. Equal patch tokens do not mean
equal runtime. Grid interpolation also changes positional sampling/distributions,
so these interventions cannot isolate training bias as the unique cause.

Audit without weights/GPU: `python scripts/check_mechanism_results.py`.
Raw NPZ predictions remain local under `outputs/mechanism_v1/`.
