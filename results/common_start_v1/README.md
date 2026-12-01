# Common-start results

Shared visible geometry in 3 fixed queries; frozen VGGT; previously examined ETH3D scenes

| Start | Baseline CD | Add images: CD / reduction | Raise resolution: CD / reduction | Resolution wins |
|---|---:|---:|---:|---:|
| 4 x 336 | 0.866897 | 0.753288 / 13.11% | 0.546745 / 36.93% | 5/6 |
| 8 x 336 | 0.710521 | 0.465819 / 34.44% | 0.298762 / 57.95% | 6/6 |

Both arms add the same patch tokens within each row. Percentages use the same baseline mean, not the mean of scene percentages.

## Supplementary runtime

| Start | Add images (s) | Raise resolution (s) | Resolution / images |
|---|---:|---:|---:|
| 4 x 336 | 1.0854 | 1.0974 | 1.0110 |
| 8 x 336 | 2.3548 | 2.4067 | 1.0220 |

Runtime is measured, not equalized; no runtime-equivalence claim. This is inference, not training.

All scene-level exceptions and alternate aggregations are in paired_scene_results.csv and summary.json.
The result is an allocation effect, not evidence establishing a causal mechanism.
