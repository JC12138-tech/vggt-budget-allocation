# Third-party sources and assets

- VGGT: [source](https://github.com/facebookresearch/vggt), [paper](https://arxiv.org/abs/2503.11651). `facebook/VGGT-1B` checkpoint revision `860abec7937da0a4c03c41d3c269c366e82abdf9`. Its original non-commercial license applies; weights are not redistributed here.
  - Head-tap caching follows the official aggregator's four-layer approach. The guarded local patch preserves upstream licensing and records original/actual hashes.
  - Pose AUC follows [evaluation code at 4b8be14](https://github.com/facebookresearch/vggt/blob/4b8be14b574b58c91ecd699122daf3d8004901d4/evaluation/test_co3d.py). The reference is downloaded locally for independent verification, not vendored; a NumPy implementation and verification record are included.
- RobustVGGT: [source](https://github.com/cvlab-kaist/RobustVGGT), [paper](https://arxiv.org/abs/2512.04012). Pinned commit `a1dd6310c9447ca6d25cf4efbd5c46fb625d8a58`. Upstream source/demo images/licenses are downloaded locally, not vendored.
- ETH3D: [data](https://www.eth3d.net/datasets), [documentation](https://www.eth3d.net/documentation). Download directly and retain provider terms. Data/archives/scans are not redistributed.
- pycolmap 4.2.1: [COLMAP](https://github.com/colmap/colmap), used for camera projection. We checked the ETH3D depth generator and [NVIDIA DVLT's depth-undistortion approach](https://github.com/nv-tlabs/dvlt/blob/main/src/dvlt/scripts/preprocess/eth3d/undistort_depth.py) while independently implementing and validating our mapping; neither source file is copied into this repository.

The course handout is excluded from Git. Earlier drafts are archived; `proposal/main.tex` and `docs/EXPERIMENT_SETUP.md` describe the active direction.
