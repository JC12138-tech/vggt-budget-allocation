# View-count and budget extension

New settings: 153; status: {'oom_under_declared_cap': 30, 'ok': 123}. Timing anchors: 16.

This is a post-hoc extension on already examined scenes, not a fresh untouched test set. Original v1 is unchanged.

## Budget comparisons

| Grid | Budget (s) | Rule | Coverage | AbsRel ↓ | AUC@30 ↑ |
| --- | ---: | --- | --- | ---: | ---: |
| expanded | 0.5 | all_views | 0/6 | — | — |
| expanded | 0.5 | fixed | 6/6 | 0.09903 | 0.41667 |
| expanded | 0.5 | more_pixels | 6/6 | 0.09903 | 0.41667 |
| expanded | 0.5 | more_views | 6/6 | 0.21134 | 0.14938 |
| expanded | 0.5 | oracle | 6/6 | 0.09846 | 0.38827 |
| expanded | 1.0 | all_views | 0/6 | — | — |
| expanded | 1.0 | fixed | 6/6 | 0.09903 | 0.41667 |
| expanded | 1.0 | more_pixels | 6/6 | 0.09535 | 0.49630 |
| expanded | 1.0 | more_views | 6/6 | 0.23318 | 0.21173 |
| expanded | 1.0 | oracle | 6/6 | 0.08307 | 0.41667 |
| expanded | 2.0 | all_views | 3/6 | 0.21362 | 0.24444 |
| expanded | 2.0 | fixed | 6/6 | 0.07311 | 0.56728 |
| expanded | 2.0 | more_pixels | 6/6 | 0.07311 | 0.56728 |
| expanded | 2.0 | more_views | 6/6 | 0.22543 | 0.23457 |
| expanded | 2.0 | oracle | 6/6 | 0.05569 | 0.57037 |
| expanded | 4.0 | all_views | 6/6 | 0.18162 | 0.38519 |
| expanded | 4.0 | fixed | 6/6 | 0.04622 | 0.70432 |
| expanded | 4.0 | more_pixels | 6/6 | 0.04642 | 0.71605 |
| expanded | 4.0 | more_views | 6/6 | 0.18162 | 0.38519 |
| expanded | 4.0 | oracle | 6/6 | 0.04251 | 0.71358 |
| expanded | 8.0 | all_views | 6/6 | 0.13539 | 0.54630 |
| expanded | 8.0 | fixed | 6/6 | 0.04749 | 0.74630 |
| expanded | 8.0 | more_pixels | 6/6 | 0.04196 | 0.84630 |
| expanded | 8.0 | more_views | 6/6 | 0.13539 | 0.54630 |
| expanded | 8.0 | oracle | 6/6 | 0.03729 | 0.79012 |
| expanded | 10.0 | all_views | 6/6 | 0.10616 | 0.64815 |
| expanded | 10.0 | fixed | 6/6 | 0.04749 | 0.74630 |
| expanded | 10.0 | more_pixels | 6/6 | 0.04196 | 0.84630 |
| expanded | 10.0 | more_views | 6/6 | 0.10616 | 0.64815 |
| expanded | 10.0 | oracle | 6/6 | 0.03729 | 0.79012 |
| original | 0.5 | all_views | 0/6 | — | — |
| original | 0.5 | fixed | 6/6 | 0.09903 | 0.41667 |
| original | 0.5 | more_pixels | 6/6 | 0.09903 | 0.41667 |
| original | 0.5 | more_views | 6/6 | 0.21134 | 0.14938 |
| original | 0.5 | oracle | 6/6 | 0.09846 | 0.38827 |
| original | 1.0 | all_views | 0/6 | — | — |
| original | 1.0 | fixed | 6/6 | 0.09903 | 0.41667 |
| original | 1.0 | more_pixels | 6/6 | 0.09535 | 0.49630 |
| original | 1.0 | more_views | 6/6 | 0.22036 | 0.19506 |
| original | 1.0 | oracle | 6/6 | 0.08307 | 0.41667 |
| original | 2.0 | all_views | 3/6 | 0.21362 | 0.24444 |
| original | 2.0 | fixed | 6/6 | 0.07311 | 0.56728 |
| original | 2.0 | more_pixels | 6/6 | 0.07311 | 0.56728 |
| original | 2.0 | more_views | 6/6 | 0.16520 | 0.35370 |
| original | 2.0 | oracle | 6/6 | 0.05569 | 0.57037 |
| original | 4.0 | all_views | 6/6 | 0.18162 | 0.38519 |
| original | 4.0 | fixed | 6/6 | 0.04622 | 0.70432 |
| original | 4.0 | more_pixels | 6/6 | 0.04642 | 0.71605 |
| original | 4.0 | more_views | 6/6 | 0.18162 | 0.38519 |
| original | 4.0 | oracle | 6/6 | 0.04461 | 0.69753 |
| original | 8.0 | all_views | 6/6 | 0.13539 | 0.54630 |
| original | 8.0 | fixed | 6/6 | 0.04749 | 0.74630 |
| original | 8.0 | more_pixels | 6/6 | 0.04749 | 0.74630 |
| original | 8.0 | more_views | 6/6 | 0.13539 | 0.54630 |
| original | 8.0 | oracle | 6/6 | 0.04002 | 0.72099 |
| original | 10.0 | all_views | 6/6 | 0.10616 | 0.64815 |
| original | 10.0 | fixed | 6/6 | 0.04749 | 0.74630 |
| original | 10.0 | more_pixels | 6/6 | 0.04749 | 0.74630 |
| original | 10.0 | more_views | 6/6 | 0.10616 | 0.64815 |
| original | 10.0 | oracle | 6/6 | 0.04002 | 0.72099 |

## Paired scene counts: larger input vs more views

Negative differences favor larger input; equal scene weights after averaging seed slots.

- original, 0.5s: mean difference -0.11231; better/tied/worse = 6/0/0.
- original, 1s: mean difference -0.12500; better/tied/worse = 6/0/0.
- original, 2s: mean difference -0.09209; better/tied/worse = 5/0/1.
- original, 4s: mean difference -0.13520; better/tied/worse = 6/0/0.
- original, 8s: mean difference -0.08790; better/tied/worse = 5/0/1.
- original, 10s: mean difference -0.05866; better/tied/worse = 5/0/1.
- expanded, 0.5s: mean difference -0.11231; better/tied/worse = 6/0/0.
- expanded, 1s: mean difference -0.13783; better/tied/worse = 6/0/0.
- expanded, 2s: mean difference -0.15231; better/tied/worse = 6/0/0.
- expanded, 4s: mean difference -0.13520; better/tied/worse = 6/0/0.
- expanded, 8s: mean difference -0.09343; better/tied/worse = 6/0/0.
- expanded, 10s: mean difference -0.06420; better/tied/worse = 6/0/0.

## Timing and interpretation

- Budgets constrain median GPU-resident camera+depth forward time, not end-to-end runtime or a hard timeout. Min/max repeats are preserved.
- Original and extension costs were measured in separate sessions. Inspect timing_anchors.json before treating their concatenation as a stable cost ranking.
- Timing anchors are not extra seeds and do not replace original quality measurements. New fixed baselines use development data only.
- Pipes has only 14 images, so fixed counts 16/24/32 cannot cover both development scenes; they are not eligible as a universal fixed-count baseline. Scene-relative 'all' remains eligible.
- Every configuration retains the same query IDs/GT masks; added counts extend the same seed-specific N=12 context prefix.
- No 100+ image experiment, learned selector, extra resolution or surface benchmark was added.
