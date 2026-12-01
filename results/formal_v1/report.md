# Frozen formal evaluation

Quality means weight scenes equally after averaging subset seed slots. All-view outputs and coincident randomly drawn subsets reuse the same saved measurement (same ID); they are not independent repeats.

Budget feasibility uses offline measured full-forward cost. Profiling overhead is excluded, so these are benchmark allocation rules, not deployable online selectors. Oracle consults test GT and is an analysis bound only.

| Budget (s) | Rule | Full-seed scene coverage | AbsRel ↓ | AUC@30 ↑ |
| --- | --- | --- | --- | --- |
| 0.5 | all_views | 0/6 | — | — |
| 0.5 | fixed | 6/6 | 0.0990 | 0.4167 |
| 0.5 | more_pixels | 6/6 | 0.0990 | 0.4167 |
| 0.5 | more_views | 6/6 | 0.2113 | 0.1494 |
| 0.5 | oracle | 6/6 | 0.0985 | 0.3883 |
| 1.0 | all_views | 0/6 | — | — |
| 1.0 | fixed | 6/6 | 0.0990 | 0.4167 |
| 1.0 | more_pixels | 6/6 | 0.0954 | 0.4963 |
| 1.0 | more_views | 6/6 | 0.2204 | 0.1951 |
| 1.0 | oracle | 6/6 | 0.0831 | 0.4167 |
| 2.0 | all_views | 3/6 | 0.2136 | 0.2444 |
| 2.0 | fixed | 6/6 | 0.0731 | 0.5673 |
| 2.0 | more_pixels | 6/6 | 0.0731 | 0.5673 |
| 2.0 | more_views | 6/6 | 0.1652 | 0.3537 |
| 2.0 | oracle | 6/6 | 0.0557 | 0.5704 |
| 4.0 | all_views | 6/6 | 0.1816 | 0.3852 |
| 4.0 | fixed | 6/6 | 0.0462 | 0.7043 |
| 4.0 | more_pixels | 6/6 | 0.0464 | 0.7160 |
| 4.0 | more_views | 6/6 | 0.1816 | 0.3852 |
| 4.0 | oracle | 6/6 | 0.0446 | 0.6975 |

Compare quality only on common feasible scenes; coverage differences can bias the table. OOM means infeasible, not a numerical quality score. Dense predictions remain in outputs/formal_v1; detail controls are in measurements.json and are excluded from policy selection.

## Paired comparison against the frozen fixed rule

Negative AbsRel differences favor the named rule. Each point is one scene, with subset seeds averaged first.

| Budget (s) | Rule | Common scenes | Mean AbsRel difference | Better / tied / worse scenes |
| --- | --- | --- | --- | --- |
| 0.5 | more_views | 6 | +0.1123 | 0 / 0 / 6 |
| 0.5 | more_pixels | 6 | +0.0000 | 0 / 6 / 0 |
| 0.5 | oracle | 6 | -0.0006 | 1 / 5 / 0 |
| 1.0 | more_views | 6 | +0.1213 | 0 / 0 / 6 |
| 1.0 | more_pixels | 6 | -0.0037 | 3 / 0 / 3 |
| 1.0 | oracle | 6 | -0.0160 | 4 / 2 / 0 |
| 2.0 | more_views | 6 | +0.0921 | 1 / 0 / 5 |
| 2.0 | more_pixels | 6 | +0.0000 | 0 / 6 / 0 |
| 2.0 | all_views | 3 | +0.1618 | 0 / 0 / 3 |
| 2.0 | oracle | 6 | -0.0174 | 2 / 4 / 0 |
| 4.0 | more_views | 6 | +0.1354 | 0 / 0 / 6 |
| 4.0 | more_pixels | 6 | +0.0002 | 0 / 5 / 1 |
| 4.0 | all_views | 6 | +0.1354 | 0 / 0 / 6 |
| 4.0 | oracle | 6 | -0.0016 | 5 / 1 / 0 |

## Detail control

Matched source-detail reduction followed by upsampling to 518. Negative differences favor the reduced-detail input.

- Detail 224 → 518: scene-equal AbsRel difference -0.0079, 6 scenes. This does not identify a unique internal mechanism.
- Detail 336 → 518: scene-equal AbsRel difference -0.0171, 6 scenes. This does not identify a unique internal mechanism.

## Timing sensitivity

Feasibility uses the median of three repeats. Counts below flag settings whose repeat range crosses the budget; rankings at such boundaries should not be interpreted as stable timing advantages.

- 0.5 seconds: 0/168 valid native settings cross the threshold across repeats.
- 1.0 seconds: 0/168 valid native settings cross the threshold across repeats.
- 2.0 seconds: 0/168 valid native settings cross the threshold across repeats.
- 4.0 seconds: 5/168 valid native settings cross the threshold across repeats.
