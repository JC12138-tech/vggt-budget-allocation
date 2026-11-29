# Data and evaluation coordinates

Primary sources: [ETH3D datasets](https://www.eth3d.net/datasets), [official documentation](https://www.eth3d.net/documentation).

## First stage: undistorted RGB + camera truth

Download a **high-res training** scene's `_dslr_undistorted.7z`, starting with `pipes`, and extract under `data/eth3d/`. The importer accepts PINHOLE/SIMPLE_PINHOLE cameras and checks RGB/calibration dimensions.

Locate `cameras.txt` and `images.txt` in the extracted archive. Choose the image root so each NAME in `images.txt` resolves relative to it. The paths below are explicit placeholders for the actual archive layout:

```bash
python -m vggt_budget import-eth3d \
  --scene pipes \
  --cameras data/eth3d/pipes/PATH_TO_CALIBRATION/cameras.txt \
  --images-txt data/eth3d/pipes/PATH_TO_CALIBRATION/images.txt \
  --image-root data/eth3d/pipes/PATH_TO_IMAGE_ROOT \
  --output data/manifests/pipes.json
python -m vggt_budget plan --manifest data/manifests/pipes.json --config configs/pilot.json --output outputs/plans/pipes.json
python -m vggt_budget run --plan outputs/plans/pipes.json --output outputs/pipes-first-check --limit 1
```

The archive layout has not yet been validated locally, so it is not guessed here. The importer selects three evenly indexed starting query views; inspect/freeze them during development before comparisons. Synthetic COLMAP tests are included; real ETH3D integration remains a milestone.

## Depth alignment gate

**Official `_depth.7z` files match distorted original RGB, not the pre-undistorted photos.** Their `.JPG` filenames contain raw float32 row-major depth, not JPEG pixels; infinity means invalid depth. Do not pair them directly with undistorted RGB. [Official explanation](https://www.eth3d.net/documentation)

Before evaluating depth, render scans/occlusion geometry into undistorted cameras or perform validated distortion-aware reprojection. Preserve invalid/occluded regions and check correspondences and camera conventions. Renaming or resizing is insufficient.

The importer therefore enables camera GT only. The runner supports a query's **already aligned, native RGB-sized** `.npy` depth if its manifest explicitly contains:

```json
{
  "depth_npy": "/absolute/local/path/to/aligned_depth.npy",
  "depth_alignment_verified": true
}
```

Set the flag only after geometric validation. Code checks the declaration and dimensions, but cannot certify a supplied map's actual correctness.

## Manifest and evaluation contract

Manifests are machine-local, ignored by Git and regenerated per machine. Fields: `schema_version`, `scene`, `query_ids`, `views`. Each view has a unique string `id`, absolute `image` path, optional 3×4 world-to-camera `w2c` and native 3×3 `K`. Ground truth is read for evaluation only after model inference.

- The same three query images occur first, in fixed order, in every subset.
- Relative rotation and translation direction use the same query pairs. Degenerate baselines are counted, not treated as zero error.
- Native RGB is resized with preserved aspect and white padding; transforms are recorded.
- Verified depth is evaluated at common native-image coordinates; invalid GT is preserved. One shared scale aligns all query maps, never one scale per image.
- Query-depth precision is not whole-scene completeness. Scan/occlusion surface evaluation is a separate extension, not implemented here.

Datasets, local paths and dense predictions stay out of Git. Share reviewed aggregate records with provenance.
