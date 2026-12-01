# Why do additional images have limited benefit?

2026-12-01. New user-authorized diagnostic. The previous detail/resize/grid
interventions and the proposed query/context-quality experiment are retired from
the poster. Their raw files stay unchanged for traceability.

## Question, evidence, and decision rule

At fixed image size, do additional photographs contain recoverable complementary
detail, and does its recovery track frozen VGGT's geometry improvement?

- EpiMISR (https://arxiv.org/abs/2401.16972), section IV-D: even a dedicated
  multi-image super-resolution model has diminishing gains between 8 and 16
  images in its experiment; registration and fusion matter. Not a universal limit.
- Farsiu et al., TIP 2004 (https://people.duke.edu/~sf59/SRfinal.pdf): multi-frame
  reconstruction depends on the assumed image formation, blur, and registration.
- DA-VGGT (https://arxiv.org/abs/2607.01885): redundant input distributions can
  harm VGGT. This is a conditional explanation, not a diagnosis of our data.

Do NOT assume saturation. Compare fixed-resolution saved VGGT Chamfer curves
with a separate known-geometry image-recovery diagnostic. Continued recovery
gains show useful detail remains in these observations. Flat recovery curves
alone do not prove an intrinsic information limit: the diagnostic has its own
regularization, photometric and image-formation limitations. Different RGB and
geometry curves cannot by themselves identify a VGGT attention mechanism.

## Data and controls

Use the existing ETH3D scene split, same three query images, same seeded nested
context order. All input photos are resized directly to longest edge 336 with
the same PIL bicubic operation as VGGT. No model training or high-resolution
context image is used. Native query RGB resized to 672 is a scoring reference.

The recovery diagnostic uses small approximately planar surface patches so that
known camera/depth geometry supplies a physically interpretable homography.
This isolates fixed visible surfaces, not newly exposed scene area. It does NOT
represent all thin structures or all scene geometry.

Select at most two nonoverlapping 64x64 patches per query using fixed grid
candidates. ETH3D GT is sparse: require >=10% valid GT, at least 5% retained
scoring pixels after the fixed border/planarity mask, and plane relative depth
RMSE <=1%; rank
eligible patches by texture of the upsampled 336 query, never by reconstruction
results or high-resolution reference texture. Use a fixed GT-valid planar mask,
away from patch boundaries, for every count and seed. Never fill missing GT.
Record any missing
patches; do not replace an unsuccessful scene after seeing results.

## Known-geometry recovery baseline

Fit inverse optical depth to normalized query rays. For every source photo,
project the query plane into the source camera. Each observed 336 pixel is
modeled as a 3x3 quadrature average of bilinearly interpolated 672 query values.
Use actual source GT optical depth at each pixel center to reproject its center
to the query: the plane supplies only the within-pixel footprint Jacobian.
Check source depth against the plane and projected query depth against actual
query GT (relative tolerance 1%). Exclude invalid centers and footprints outside
the patch. This corrects center misregistration from approximate planarity.
All these geometry inputs are GT-assisted diagnostics, never VGGT inputs.

Construct sparse operators A_i and observed luminance b_i. Normalize each
context's affine brightness against the low-resolution query baseline only
(bounded gain/bias); no sharp reference is used in real-data optimization.
Solve with conjugate gradients:

    mean_i ||A_i x - b_i||^2 + lambda ||x - x_bicubic||^2

lambda=0.002, same for every count, scene and seed. The mean uses only frames
with at least one valid measurement in this patch; adding an invisible image
does not change regularization. The frame mean prevents
duplication from changing the data/prior balance. Score un-clipped linear
solutions; clip only for display. Record solver residuals and convergence.
This is a simple linear reconstruction baseline, not an EpiMISR reproduction.
Real downsampling is bicubic, while the approximate operator uses area samples;
lighting, view dependence, plane error and this blur mismatch can all limit it.

Development checks: the initial 85% dense-GT gate yielded almost no patches,
so it was replaced by the sparse-GT gate above before evaluation. Both development
scenes ran successfully, but real-photo recovery was substantially worse than
the matched-forward control. Before evaluation, add (a) a one-query-photo
reconstruction with the same operator/prior and (b) a robust real-data companion:
four IRLS iterations with weights delta/sqrt(residual^2+delta^2), delta=0.02.
Keep the original squared-error baseline; do not replace it based on results.
The one-photo diagnostic does not have a corresponding existing VGGT run.
Report the real observation-to-sharp-reference forward residual to expose
image-formation mismatch. These diagnostic references are evaluation only.
The development-only plane-center attempt is archived separately: its real
photometric mismatch motivated the exact-GT center correction above. Evaluation
has not started during these implementation changes. No evaluation outcome is
used to choose the correction or patches.

## Mandatory validation and negative controls

1. Identity and known-shift projection tests; operator rows sum to one;
   photometric identity; no source-reference brightness fit.
2. A noiseless matched-forward positive control b_i=A_i*x_reference using the
   same actual geometry, masks and regularizer. Clearly labeled SYNTHETIC:
   tests solver/measurement complementarity; never substitutes for real photos.
3. Repeat the same observations: normalized normal equations must be invariant.
4. A synthetic subpixel-shift example must recover more detail when genuinely
   different sampling phases are supplied. Identical repeats must not do so.
5. Existing frozen inference/evaluation sources and saved Chamfer provenance
   remain unchanged. Reuse native 336 results, including OOM/unavailable cases.

## Reporting

Report real-image PSNR, MSE and gradient MSE on fixed masks; matched-forward
control separately; effective measurement row counts and solver convergence.
Aggregate patches within query, queries within scene, then equal scene weights.
Seeds are subset-order slots, not independent scenes. Only compare view counts
available in all six evaluation scenes for the primary aggregate; show larger
counts separately. Report every scene, negative results, and leave-one-scene-out
directions. Preserve raw patch/seed rows and reproducible plots.

The initial development run is for implementation validation. Freeze code,
configuration, selected patches and input fingerprints before the six-scene
evaluation. These scenes have been inspected previously: this is exploratory
mechanism analysis, not a new held-out benchmark. A failure to cleanly distinguish
causes is a valid outcome and must not be presented as proven redundancy.
