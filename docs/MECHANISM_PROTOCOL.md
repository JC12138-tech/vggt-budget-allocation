# Mechanism study: where does input-size sensitivity enter frozen VGGT?

Protocol written before new inference, 2026-12-01. This is an exploratory,
post-hoc study on previously examined ETH3D scenes, not a new held-out benchmark.
Weights remain frozen; these are inference interventions, not training runs.

## Literature reviewed before design

| Primary source | Relevant evidence | Consequence for this study |
|---|---|---|
| [VGGT, CVPR 2025](https://arxiv.org/html/2503.11651v1), sections 3.2–3.4 | DINO image encoding, alternating frame/global attention, dense and camera heads; training uses 2–24 views, maximum dimension 518. | Separate encoding from geometry aggregation; do not attribute all improvements to new source detail or prove training bias from inference alone. |
| [ReDT, October 2026 preprint](https://arxiv.org/html/2610.25517v1), sections 3.2–3.3 | Downsample/upsample controls, feature-distribution drift and compact effective rank motivate resolution-decoupled latent reasoning, chiefly studied with VGGT-Omega at HD scales. | Our detail control is not novel. Test stage-specific interventions in original VGGT at 336/504; its HD degradation does not predict our sub-518 direction. |
| [HD-VGGT, March 2026 preprint](https://arxiv.org/html/2603.27222v1), section 3.2 | Separates coarse geometry from guided high-resolution feature refinement. | Include a decoder-only lift to distinguish a denser output grid from changes to geometric reasoning. We do not reproduce its learned architecture. |
| [FlexiViT, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Beyer_FlexiViT_One_Model_for_All_Patch_Sizes_CVPR_2023_paper.pdf), sections 3.2–3.4 | Token-grid flexibility is learned; ordinary pretrained models can be sensitive to discretization changes. | Feature interpolation is an out-of-distribution intervention, not a guaranteed improved model; add a round-trip interpolation control. |

These papers establish related mechanisms, not the answer for this checkpoint,
hardware and evaluation. We claim neither the first study of resolution nor a
new general-purpose reconstruction architecture.

## Question and preregistered comparisons

Does the larger-input advantage require new visual detail, a different image
encoding, or denser downstream spatial reasoning? Let E be the image encoder
edge, F the aggregation edge, and D the dense decoder edge. Patch size stays 14.
L=336 (24x24 patches), H=504 (36x36 patches). H is near the original 518 training
scale and gives an exact integer patch-token allocation match.

| ID | N | source detail | E | F | D | Purpose |
|---|---:|---:|---:|---:|---:|---|
| LL | 4 | 336 | 336 | 336 | 336 | Unmodified low-resolution reference |
| LH | 4 | 336 | 336 | 504 | 504 | Lift encoder patch features before aggregation |
| HL | 4 | 336 | 504 | 336 | 336 | Encode enlarged low-detail RGB, reduce features before aggregation |
| HH | 4 | 336 | 504 | 504 | 504 | Enlarge low-detail RGB throughout model |
| native_HH | 4 | 504 | 504 | 504 | 504 | Adds actual source detail relative to HH |
| decoder_lift | 4 | 336 | 336 | 336 | 504 | Lift only four DPT tap feature maps; camera tokens unchanged |
| round_trip | 4 | 336 | 336 | 336 | 336 | Encoder features 24→36→24 before aggregation |
| more_views | 9 | 336 | 336 | 336 | 336 | 9x24² = 4x36² = 5184 image patch tokens |

Planned contrasts: HH−LL (fixed-detail size sensitivity), LH−LL and HH−HL
(fusion+decoder effect at each encoding), HL−LL and HH−LH (encoding effect at
each fusion grid), decoder_lift−LL, round_trip−LL, native_HH−HH (detail), and
native_HH−more_views (matched image-patch-token allocation). Negative Chamfer
difference is an improvement. Report all contrasts even if hypotheses fail.
The two-factor interaction HH−HL−LH+LL tests whether stage effects add linearly.

Hypothesis to test, not assume: lifting the fusion grid can recover part of the
size benefit without new image information; decoder lifting alone cannot explain
all of it. A harmful round trip or inconsistent contrasts weakens a clean causal
interpretation. Encoder-scale and training-distribution explanations remain
partly confounded without retraining; do not claim to prove training causation.

## Implementation and safeguards

- Runtime hooks only; preserve all frozen inference/evaluation sources and checkpoint.
- Bicubic RGB resize uses existing letterbox/detail-control code. Bilinear feature
  resize uses align_corners=False, FP32 interpolation then restores tensor dtype;
  special tokens are not resized. Exact same-size path is an identity.
- Grid changes also change positional coordinates and decoder sampling; F effects
  are not a pure attention-token-count intervention. Rounded letterbox content
  boundaries can differ by subpixel amounts across grids.
- DPT receives D-sized image-shaped input for shape only. Camera head sees the
  original aggregation taps; its intrinsics are expressed at D resolution.
- For LL, compare all saved depth/K/pose arrays bitwise against the prior 4x336
  run on the identical scene/seed. An anchor mismatch blocks interpretation.
- Deterministic nested image subsets, first three fixed query images, seeds 0/1/2.
  Run both development scenes first (pipes, courtyard), then all six evaluation
  scenes. No configuration selection on evaluation results. Eight conditions per
  seed, 192 physical runs, including 24 anchors. Do not count seeds as new scenes.
  Coincident seed subsets are explicitly repeated and retained as logical seed
  slots; they are not independent samples. Anchors match by exact image IDs.
- Same 6.25 GiB allocator cap, FP32 weights, BF16 backbone, FP32 heads, one warmup
  and three timed complete forwards. No cached image encoding in timed forwards.
  Equal patch tokens is NOT equal runtime: frame attention costs N*P², global
  attention (N*P)², and camera/register tokens add 5N. Report measured costs.
- Common-query Chamfer protocol is unchanged: same GT cache/masks, one pooled
  Sim(3), exact unsquared bidirectional NN mean. Also report scene-normalized
  Chamfer, depth and per-scene differences, including leave-one-scene-out means.
  This measures shared visible geometry, not full-scene coverage.

## Internal probe

As supporting evidence, use GT-visible correspondences between the same three
queries. Project GT 3D points into the other query, require in-frame valid target
depth with relative z agreement <=1%, and retain up to 256 evenly spaced points
per directed pair. No predictions select the mask. Compare nearest-cosine
retrieval in this candidate set at DINO output and final global aggregation
features, reporting correctness within 1% of the native image diagonal and
median normalized pixel error. This is a limited descriptor probe, not the
network's tracking output, attention weights, or an independent accuracy proof.
Feature collection and probe evaluation are excluded from timed forwards.

## Completion criteria

Freeze config, driver, hook/probe source and plans before inference. Verify no-op
anchors and finite outputs, score every successful run, report all OOM/failures,
publish raw measurements and paired contrasts with figures and a Chinese summary.
If interventions fail, report the negative result rather than forcing a cause.
