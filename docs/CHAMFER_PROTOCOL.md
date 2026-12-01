# Common-query 3D evaluation v1

Authorized 2026-12-01 after the depth/pose study. This is a **post-hoc metric extension**, not a preregistered independent experiment. Existing inference code, results, timing and original metric reports remain immutable.

## Quantity and scope

Primary metric: **Overall = (Accuracy + Completeness)/2**, where Accuracy is the mean predicted-to-GT nearest-point Euclidean distance and Completeness is the reverse mean. Distances are **not squared**, capped or trimmed. Both components are reported. The point cloud is made from predicted depth with predicted intrinsics/extrinsics, not GT cameras and not the unused direct point head.

VGGT [§4.3](https://arxiv.org/html/2503.11651v1#S4.SS3) reports these metrics and Umeyama alignment on ETH3D. Our three fixed queries and common evaluation sampling differ from its ten-frame protocol. Our metric describes **the sampled common-query visible geometry**, not full-scene surface completeness or the official ETH3D leaderboard protocol.

## Fixed geometry and sampling

1. Reuse the original three query IDs, 518-long-edge evaluation grid and finite-positive GT mask. Use **every valid sampled pixel**; no confidence filtering, voxel reduction, quality-dependent filtering or selected visual crop. Context-view outputs are excluded from evaluation so all input counts are judged on the same target geometry.
2. GT depth uses the original nearest-neighbor sampling of the verified native undistorted depth. Reconstruct GT points at common-grid ray centers with native COLMAP intrinsics and poses. Native COLMAP pixel centers use `(x+0.5,y+0.5)`. GT depth at a common center is the existing nearest-native-pixel approximation.
3. Map each common center into the saved prediction canvas using its exact resize/letterbox transform. Sample predicted optical-z depth by the original bilinear rule with content-edge replication. Unproject using the **nominal common ray position**, predicted K and predicted world-to-camera pose; VGGT array-coordinate centers use integer indices. Do not substitute GT K or poses.
4. Pool the three query point sets. Fit **one** least-squares Umeyama similarity from all known same-pixel predicted/GT correspondences: positive uniform scale, proper rotation (no reflection), translation. All queries share this transform. No per-view fit, ICP, deformation, BA or manual adjustment. GT is used only for evaluation; the alignment removes global coordinate/scale ambiguity and is not a deployable correction.
5. Run exact Euclidean nearest-neighbor search in both directions on the pooled aligned prediction and GT. Weight every sampled point equally within the scene. Thus images with more valid pixels contribute more points; this is not uniform surface-area sampling. Keep this density unchanged across configurations.
6. Also retain mean same-pixel 3D correspondence error, per-query diagnostics and GT-size-normalized Overall as auxiliary diagnostics. They do not replace the declared primary metric. Invalid predictions on the fixed mask or degenerate alignment are explicit failures, never silently removed.

## Sources and comparisons

- Re-evaluate all unique settings from the frozen two-scene development run, six-scene formal run (including both detail controls), and 153 new extension settings. The 16 repeat timing anchors are excluded from quality replication. Existing OOM rows remain infeasible.
- Preserve the original 1,080 allocation slots across original/expanded grids and six budgets, renaming the original metric-dependent choices `fixed_depth` and `oracle_depth` in the new report. Neither view-priority nor size-priority choices change.
- Add `fixed_chamfer`, chosen only from development scenes with the existing coverage/feasibility/tie rules, and `oracle_chamfer`, a test-GT analysis bound. Oracle is not an online method. Pipes has only 14 views, so larger numeric counts remain ineligible as universal fixed counts.
- Average seed slots within scene, then weight scenes equally. All-view and duplicate subsets are reused measurements, not independent runs. Report coverage, paired per-scene differences, both grid sizes, all six time budgets and the two fixed-N=4 detail/size contrasts. Preserve timing boundary/sensitivity analysis.
- GPU forward budgets retain the original definition. CPU reconstruction, alignment and nearest-neighbor evaluation time are reported separately and do not change the saved model inference costs. No inference or training rerun is required.

## Validation before scoring

Synthetic checks cover known Sim(3) recovery, forbidden reflections, cross-view distortion that a global fit cannot hide, nearest-neighbor distances against brute force, native/predicted pixel-center conventions across sizes, exact agreement with frozen depth sampling/masks, and explicit invalid-geometry handling. Freeze metric configuration, geometry code, input inventories and GT-cache hashes before real prediction scoring. The result audit must confirm all expected settings, no changed old selections, source integrity, aggregation, controls and figure consistency.
