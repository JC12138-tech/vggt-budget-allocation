# Stage-specific mechanism experiment

Completed: 192 successful configurations, 24 bitwise-identical old anchors; 28.78 minutes across both inference/scoring sessions.

Frozen VGGT, 2 development + 6 previously examined evaluation scenes, 3 logical seed slots. This is post-hoc inference intervention, not new training or a new held-out test.

## Evaluation-scene means

| Condition | Chamfer ↓ | Scene-normalized Chamfer ↓ | Forward seconds | Encoder retrieval | Final-global retrieval |
|---|---:|---:|---:|---:|---:|
| LL | 0.866897 | 0.155393 | 0.491 | 0.1431 | 0.1536 |
| LH | 0.855483 | 0.143462 | 1.022 | 0.1431 | 0.1473 |
| HL | 0.904004 | 0.168195 | 0.608 | 0.2117 | 0.1428 |
| HH | 0.869348 | 0.160720 | 1.152 | 0.2117 | 0.2111 |
| native_HH | 0.546745 | 0.102228 | 1.165 | 0.2086 | 0.2310 |
| decoder_lift | 0.872759 | 0.156615 | 0.602 | 0.1431 | 0.1536 |
| round_trip | 1.071379 | 0.187083 | 0.490 | 0.1431 | 0.1543 |
| more_views | 0.753288 | 0.127749 | 1.128 | 0.1431 | 0.1400 |

E/F/D and condition definitions: [frozen protocol](../../docs/MECHANISM_PROTOCOL.md).
Chamfer is the average of the two unsquared NN directions after one pooled Sim(3), in GT coordinate units; shared query surface only. Retrieval is a limited GT-candidate descriptor probe, not tracking accuracy.

## All predeclared paired comparisons

| Contrast | Treatment − reference | Mean Chamfer change | Change of mean | Better scenes / 6 | Leave-one-scene-out change range |
|---|---|---:|---:|---:|---|
| fixed_detail_size | HH − LL | +0.002451 | +0.3% | 3 | [-0.078215, +0.068513] |
| fusion_at_low_encoder | LH − LL | -0.011414 | -1.3% | 4 | [-0.122412, +0.043249] |
| fusion_at_high_encoder | HH − HL | -0.034656 | -3.8% | 3 | [-0.114478, +0.015933] |
| encoder_at_low_fusion | HL − LL | +0.037107 | +4.3% | 2 | [+0.015496, +0.053333] |
| encoder_at_high_fusion | HH − LH | +0.013865 | +1.6% | 3 | [-0.047240, +0.044198] |
| decoder_only | decoder_lift − LL | +0.005862 | +0.7% | 0 | [+0.005158, +0.006820] |
| interpolation_round_trip | round_trip − LL | +0.204482 | +23.6% | 1 | [+0.077542, +0.249791] |
| new_source_detail | native_HH − HH | -0.322604 | -37.1% | 6 | [-0.386484, -0.153619] |
| equal_patch_tokens | native_HH − more_views | -0.206543 | -27.4% | 5 | [-0.345334, -0.057317] |

Average two-factor interaction (HH − HL − LH + LL): -0.023242. See per-scene interaction data; no significance claim.

The matched-token comparison has 5184 image tokens in both cases, but 5204 versus 5229 total aggregation tokens and different frame-attention cost. Use measured runtime; do not call this equal compute.

Interpolation interventions can cause distribution shifts. Neither interpolation sensitivity nor feature retrieval alone proves a particular training mechanism. Read the Chinese interpretation alongside the numeric tables.
