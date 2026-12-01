# Data and evaluation coordinates

2026-12-01: the same verified query GT and calibration now support [common-query 3D Chamfer evaluation](CHAMFER_PROTOCOL.md). All valid common-grid pixels are unprojected; no full-scene GT surface was added. The original depth sampling/alignment rules below remain unchanged.

Sources: [ETH3D datasets](https://www.eth3d.net/datasets), [official documentation](https://www.eth3d.net/documentation), [official depth creation](https://github.com/ETH3D/dataset-pipeline/blob/master/src/exe/ground_truth_creator.cc).

## Reproduce data preparation

Install the data extra in your own environment: `python -m pip install -e '.[data]'`.
On the existing WSL machine use `PYTHONPATH=.linux-deps:.data-deps`; the conda environment is unchanged.

```bash
python scripts/fetch_eth3d.py --scenes pipes courtyard
python scripts/prepare_eth3d.py --scenes pipes courtyard
python -m vggt_budget plan --manifest data/manifests/pipes.json --config configs/pilot.json --output outputs/plans/pipes-pilot-v1.json
python -m vggt_budget run --plan outputs/plans/pipes-pilot-v1.json --output outputs/pilot_v1/pipes
```

Repeat the last two commands with `courtyard`. Always choose a fresh run output directory. The downloader records URL, bytes and a locally computed SHA256; this is a transfer record, not a provider-authenticated checksum. Completed downloads/extractions are reused.

The verified official archive layout is preserved separately for each archive:

```text
data/eth3d/{scene}/
  dslr_undistorted/{scene}/dslr_calibration_undistorted/{cameras,images}.txt
  dslr_undistorted/{scene}/images/dslr_images_undistorted/*.JPG
  dslr_jpg/{scene}/dslr_calibration_jpg/{cameras,images}.txt
  dslr_jpg/{scene}/images/dslr_images/*.JPG
  dslr_depth/{scene}/ground_truth_depth/dslr_images/*.JPG
  aligned_queries/*.JPG.npy
```

Pipes has 14 views, with 6220×4141 undistorted RGB and 6048×4032 original RGB/depth. The importer sorts image IDs numerically and selects three evenly indexed query images before observing model quality. Those queries are retained first in all settings; context subsets are nested across counts and shared across resolutions.

Courtyard has 38 views and multiple calibrated cameras; its undistorted dimensions vary slightly by camera. Mapping uses each image's actual camera, never a single hard-coded camera or image size. Query IDs are pipes `[1,7,14]` and courtyard `[1,19,38]`.

## Depth alignment and validation

ETH3D's depth `.JPG` files are **raw float32 optical-axis z**, with infinity marking missing data. They match the **distorted** camera. The official generator writes `image_point.z()` at the projected pixel; depth is not Euclidean ray distance. Undistortion preserves the camera pose and hence z.

For each native pinhole pixel center (x+0.5,y+0.5), `vggt_budget/eth3d.py` computes the camera ray, projects it through the original THIN_PRISM_FISHEYE camera using pycolmap, converts back to zero-centered array coordinates, and samples depth by nearest neighbor. It keeps invalid samples and out-of-bounds pixels invalid, with no hole filling or edge clamping. Processing 64 rows at a time bounds CPU memory. Only the three query depths need conversion.

Before declaring a query aligned, preparation checks:

- Distorted and undistorted camera poses agree for **every** image.
- Original depth byte count and RGB dimensions match calibration.
- Reprojecting original RGB agrees with the provider's independently generated undistorted RGB (sampled mean absolute difference ≤10/255, a gross-error gate fixed before inference).
- Mapping rays back gives maximum pixel error ≤0.01.
- At least 1% of the native map has valid depth.

The numerical records are saved in `data/manifests/{scene}.alignment.json`. Synthetic tests independently check the half-pixel convention and preservation of invalid/out-of-bounds samples. For pipes, RGB MAE is about 1.0/255 and maximum ray roundtrip error is below 0.000001 pixels. This validates coordinates; it does not eliminate dataset scan/calibration errors or depth discontinuity sampling effects.

The same general pycolmap mapping is also used by [NVIDIA DVLT preprocessing](https://github.com/nv-tlabs/dvlt/blob/main/src/dvlt/scripts/preprocess/eth3d/undistort_depth.py). Our implementation is independently written, uses explicit pixel centers, checks source bounds, preserves invalid geometry and validates against RGB. The [COLMAP convention](https://github.com/colmap/colmap/blob/main/src/colmap/sensor/models/thin_prism.h) places the first pixel center at (0.5,0.5).

## Evaluation contract

Manifests contain local absolute paths and are regenerated on each machine. Dense predictions, datasets and manifests stay out of Git. A query's `depth_alignment_verified: true` is written only after the checks above; a manually supplied flag alone cannot certify correctness.

- Camera metrics use the same query pairs, with world-to-camera extrinsics. The oriented diagnostic retains translation sign; v2 AUC separately follows released VGGT's sign-ambiguous convention. Degenerate baselines are counted. See [metric conventions](FORMAL_PROTOCOL.md).
- RGB is resized directly from the original full-resolution undistorted image, preserving aspect ratio and white-padding to a square.
- All predictions are sampled at the same native-image coordinates on a common longest-edge-518 evaluation grid. GT uses nearest-neighbor; predictions use bilinear interpolation. The same GT validity mask applies to every configuration.
- One median GT/prediction scale is shared across all three queries. AbsRel and delta1.25 are computed per query and then averaged equally.
- These are sparse query-depth and relative-pose metrics, **not whole-scene surface accuracy/completeness**. Surface evaluation remains a separate extension.

Ground truth is used only by the evaluator, never as a model input or test-time selection signal.
