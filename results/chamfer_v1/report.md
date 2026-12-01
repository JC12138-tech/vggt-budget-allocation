# Common-query 3D Chamfer evaluation

Post-hoc scoring of saved predictions; one joint Sim(3), fixed three-query GT masks. Native GT coordinate units, unsquared distances. Not full-scene surface evaluation.

| Grid | Budget (s) | Policy | Coverage | Overall ↓ | Accuracy ↓ | Completeness ↓ |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| expanded | 0.5 | all_views | 0/6 | — | — | — |
| expanded | 0.5 | fixed_chamfer | 6/6 | 0.866897 | 0.800899 | 0.932896 |
| expanded | 0.5 | fixed_depth | 6/6 | 0.866897 | 0.800899 | 0.932896 |
| expanded | 0.5 | more_pixels | 6/6 | 0.866897 | 0.800899 | 0.932896 |
| expanded | 0.5 | more_views | 6/6 | 1.157098 | 0.908552 | 1.405644 |
| expanded | 0.5 | oracle_chamfer | 6/6 | 0.809816 | 0.763904 | 0.855729 |
| expanded | 0.5 | oracle_depth | 6/6 | 0.907377 | 0.833052 | 0.981702 |
| expanded | 1 | all_views | 0/6 | — | — | — |
| expanded | 1 | fixed_chamfer | 6/6 | 0.866897 | 0.800899 | 0.932896 |
| expanded | 1 | fixed_depth | 6/6 | 0.866897 | 0.800899 | 0.932896 |
| expanded | 1 | more_pixels | 6/6 | 0.710521 | 0.630482 | 0.790561 |
| expanded | 1 | more_views | 6/6 | 1.001481 | 0.885494 | 1.117468 |
| expanded | 1 | oracle_chamfer | 6/6 | 0.649890 | 0.631497 | 0.668284 |
| expanded | 1 | oracle_depth | 6/6 | 0.858019 | 0.745375 | 0.970664 |
| expanded | 2 | all_views | 3/6 | 0.843421 | 0.836782 | 0.850060 |
| expanded | 2 | fixed_chamfer | 6/6 | 0.627626 | 0.532932 | 0.722321 |
| expanded | 2 | fixed_depth | 6/6 | 0.627626 | 0.532932 | 0.722321 |
| expanded | 2 | more_pixels | 6/6 | 0.627626 | 0.532932 | 0.722321 |
| expanded | 2 | more_views | 6/6 | 1.021612 | 0.941314 | 1.101910 |
| expanded | 2 | oracle_chamfer | 6/6 | 0.441679 | 0.470838 | 0.412519 |
| expanded | 2 | oracle_depth | 6/6 | 0.594523 | 0.544456 | 0.644589 |
| expanded | 4 | all_views | 6/6 | 0.869144 | 0.800610 | 0.937679 |
| expanded | 4 | fixed_chamfer | 6/6 | 0.398086 | 0.314518 | 0.481655 |
| expanded | 4 | fixed_depth | 6/6 | 0.398086 | 0.314518 | 0.481655 |
| expanded | 4 | more_pixels | 6/6 | 0.397457 | 0.313988 | 0.480925 |
| expanded | 4 | more_views | 6/6 | 0.869144 | 0.800610 | 0.937679 |
| expanded | 4 | oracle_chamfer | 6/6 | 0.228614 | 0.252475 | 0.204754 |
| expanded | 4 | oracle_depth | 6/6 | 0.284071 | 0.295430 | 0.272712 |
| expanded | 8 | all_views | 6/6 | 0.535663 | 0.606967 | 0.464360 |
| expanded | 8 | fixed_chamfer | 6/6 | 0.251929 | 0.252325 | 0.251532 |
| expanded | 8 | fixed_depth | 6/6 | 0.251929 | 0.252325 | 0.251532 |
| expanded | 8 | more_pixels | 6/6 | 0.164415 | 0.177634 | 0.151195 |
| expanded | 8 | more_views | 6/6 | 0.535663 | 0.606967 | 0.464360 |
| expanded | 8 | oracle_chamfer | 6/6 | 0.162668 | 0.174833 | 0.150502 |
| expanded | 8 | oracle_depth | 6/6 | 0.209460 | 0.227124 | 0.191797 |
| expanded | 10 | all_views | 6/6 | 0.448720 | 0.527719 | 0.369721 |
| expanded | 10 | fixed_chamfer | 6/6 | 0.251929 | 0.252325 | 0.251532 |
| expanded | 10 | fixed_depth | 6/6 | 0.251929 | 0.252325 | 0.251532 |
| expanded | 10 | more_pixels | 6/6 | 0.164415 | 0.177634 | 0.151195 |
| expanded | 10 | more_views | 6/6 | 0.448720 | 0.527719 | 0.369721 |
| expanded | 10 | oracle_chamfer | 6/6 | 0.162668 | 0.174833 | 0.150502 |
| expanded | 10 | oracle_depth | 6/6 | 0.209460 | 0.227124 | 0.191797 |
| original | 0.5 | all_views | 0/6 | — | — | — |
| original | 0.5 | fixed_chamfer | 6/6 | 0.866897 | 0.800899 | 0.932896 |
| original | 0.5 | fixed_depth | 6/6 | 0.866897 | 0.800899 | 0.932896 |
| original | 0.5 | more_pixels | 6/6 | 0.866897 | 0.800899 | 0.932896 |
| original | 0.5 | more_views | 6/6 | 1.157098 | 0.908552 | 1.405644 |
| original | 0.5 | oracle_chamfer | 6/6 | 0.809816 | 0.763904 | 0.855729 |
| original | 0.5 | oracle_depth | 6/6 | 0.907377 | 0.833052 | 0.981702 |
| original | 1 | all_views | 0/6 | — | — | — |
| original | 1 | fixed_chamfer | 6/6 | 0.866897 | 0.800899 | 0.932896 |
| original | 1 | fixed_depth | 6/6 | 0.866897 | 0.800899 | 0.932896 |
| original | 1 | more_pixels | 6/6 | 0.710521 | 0.630482 | 0.790561 |
| original | 1 | more_views | 6/6 | 1.044639 | 0.878436 | 1.210842 |
| original | 1 | oracle_chamfer | 6/6 | 0.657038 | 0.634572 | 0.679504 |
| original | 1 | oracle_depth | 6/6 | 0.858019 | 0.745375 | 0.970664 |
| original | 2 | all_views | 3/6 | 0.843421 | 0.836782 | 0.850060 |
| original | 2 | fixed_chamfer | 6/6 | 0.627626 | 0.532932 | 0.722321 |
| original | 2 | fixed_depth | 6/6 | 0.627626 | 0.532932 | 0.722321 |
| original | 2 | more_pixels | 6/6 | 0.627626 | 0.532932 | 0.722321 |
| original | 2 | more_views | 6/6 | 0.796387 | 0.813637 | 0.779137 |
| original | 2 | oracle_chamfer | 6/6 | 0.446564 | 0.472408 | 0.420721 |
| original | 2 | oracle_depth | 6/6 | 0.594523 | 0.544456 | 0.644589 |
| original | 4 | all_views | 6/6 | 0.869144 | 0.800610 | 0.937679 |
| original | 4 | fixed_chamfer | 6/6 | 0.398086 | 0.314518 | 0.481655 |
| original | 4 | fixed_depth | 6/6 | 0.398086 | 0.314518 | 0.481655 |
| original | 4 | more_pixels | 6/6 | 0.397457 | 0.313988 | 0.480925 |
| original | 4 | more_views | 6/6 | 0.869144 | 0.800610 | 0.937679 |
| original | 4 | oracle_chamfer | 6/6 | 0.276553 | 0.298890 | 0.254217 |
| original | 4 | oracle_depth | 6/6 | 0.399749 | 0.321246 | 0.478252 |
| original | 8 | all_views | 6/6 | 0.535663 | 0.606967 | 0.464360 |
| original | 8 | fixed_chamfer | 6/6 | 0.251929 | 0.252325 | 0.251532 |
| original | 8 | fixed_depth | 6/6 | 0.251929 | 0.252325 | 0.251532 |
| original | 8 | more_pixels | 6/6 | 0.251929 | 0.252325 | 0.251532 |
| original | 8 | more_views | 6/6 | 0.535663 | 0.606967 | 0.464360 |
| original | 8 | oracle_chamfer | 6/6 | 0.213580 | 0.234421 | 0.192739 |
| original | 8 | oracle_depth | 6/6 | 0.254654 | 0.264505 | 0.244803 |
| original | 10 | all_views | 6/6 | 0.448720 | 0.527719 | 0.369721 |
| original | 10 | fixed_chamfer | 6/6 | 0.251929 | 0.252325 | 0.251532 |
| original | 10 | fixed_depth | 6/6 | 0.251929 | 0.252325 | 0.251532 |
| original | 10 | more_pixels | 6/6 | 0.251929 | 0.252325 | 0.251532 |
| original | 10 | more_views | 6/6 | 0.448720 | 0.527719 | 0.369721 |
| original | 10 | oracle_chamfer | 6/6 | 0.213580 | 0.234421 | 0.192739 |
| original | 10 | oracle_depth | 6/6 | 0.254654 | 0.264505 | 0.244803 |

## Size-priority minus view-priority, paired by scene

- original, 0.5s: mean Δ=-0.290201; better/tied/worse=4/0/2.
- original, 1s: mean Δ=-0.334118; better/tied/worse=5/0/1.
- original, 2s: mean Δ=-0.168760; better/tied/worse=4/0/2.
- original, 4s: mean Δ=-0.471688; better/tied/worse=6/0/0.
- original, 8s: mean Δ=-0.283735; better/tied/worse=5/0/1.
- original, 10s: mean Δ=-0.196792; better/tied/worse=5/0/1.
- expanded, 0.5s: mean Δ=-0.290201; better/tied/worse=4/0/2.
- expanded, 1s: mean Δ=-0.290960; better/tied/worse=6/0/0.
- expanded, 2s: mean Δ=-0.393986; better/tied/worse=5/0/1.
- expanded, 4s: mean Δ=-0.471688; better/tied/worse=6/0/0.
- expanded, 8s: mean Δ=-0.371249; better/tied/worse=6/0/0.
- expanded, 10s: mean Δ=-0.284306; better/tied/worse=6/0/0.

## Matched four-view controls

| Condition | Overall ↓ | Depth AbsRel ↓ | Camera AUC@30 ↑ |
| --- | ---: | ---: | ---: |
| native224 | 1.324023 | 0.173949 | 0.138272 |
| native336 | 0.866897 | 0.099033 | 0.416667 |
| native518 | 0.627626 | 0.073114 | 0.567284 |
| detail224_input518 | 0.670275 | 0.065223 | 0.422222 |
| detail336_input518 | 0.799790 | 0.056056 | 0.495679 |

- Detail 224, size_effect: mean Δ=-0.653748; better/tied/worse=6/0/0.
- Detail 224, detail_effect: mean Δ=+0.042649; better/tied/worse=2/0/4.
- Detail 336, size_effect: mean Δ=-0.067107; better/tied/worse=4/0/2.
- Detail 336, detail_effect: mean Δ=+0.172164; better/tied/worse=2/0/4.

Fixed_chamfer is development-selected; oracle_chamfer is a test-GT analysis bound. Fixed_depth/oracle_depth retain original selections. All comparisons use offline measured forward costs.
