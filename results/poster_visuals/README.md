# Actual 3D outputs and poster assets

**New quantitative 3D evidence (2026-12-01):** [common-query Chamfer figures and tables](../chamfer_v1/README.md), including [budget](../chamfer_v1/budget_chamfer.png), [view-count](../chamfer_v1/view_count_chamfer.png) and [detail-control](../chamfer_v1/detail_chamfer.png) plots. These evaluate saved predictions after a single global alignment; the qualitative clouds below retain their original GT-free display convention. [Interpretation](../../docs/CHAMFER_RESULTS_ZH.md).

These are visualizations of **saved formal VGGT predictions**, not generated illustrations. No model was rerun. The formal experiment, selection policies and numerical results are unchanged.

## 海报直接用什么

1. **[六场景 RGB → 三维点云总览](reconstructions.png)** · [PDF](reconstructions.pdf)：适合海报方法/定性结果区。每个场景使用固定的 8 张输入、518 输入尺寸、seed 0。这是一个统一的展示设置，不是在宣布 8 张最优。
2. **[相同 2 秒预算上限的对比](budget_comparison.png)** · [PDF](budget_comparison.pdf)：同一张 query 的预测深度和误差。包含 `relief` 的改善案例与 `delivery_area` 的反例；每个配置标题里的 AbsRel 是正式的三张 query 平均值，误差图标题另列当前单张值。
3. **[新增细节 vs. 输入尺寸](detail_size_comparison.png)** · [PDF](detail_size_comparison.pdf)：固定四张照片，对比原生 336、336 细节放大至 518、原生 518。它是变量控制实验，不是相同耗时对比。

单场景无文字 PNG：[office](office_pointcloud.png)、[terrace](terrace_pointcloud.png)、[relief](relief_pointcloud.png)、[playground](playground_pointcloud.png)、[delivery area](delivery_area_pointcloud.png)、[electro](electro_pointcloud.png)。每张 1800×1350，可自由排版；三张整版图同时提供高分辨率 PNG 和 PDF。

配套数值结论仍以 [六场景正式结果](../formal_v1/README.md) 为准。三维展示本身不能证明表面重建精度。

**2026-12-01 补充：** 海报预算范围和图数曲线可使用 [扩展预算图](../extension_v1/budget_extension.png) 与 [逐场景图数曲线](../extension_v1/view_count_curves.png)，均提供同名 PDF。上面的 2 秒示例保留原网格结果，不包含新增 16/24/32；不得将其标作扩展网格的配置选择。解释见 [补充结果](../../docs/EXTENSION_RESULTS_ZH.md)。

## 本机可旋转文件

在项目的 `outputs/poster_visuals/` 中：

- **`viewer.html`**：双击打开，无需联网；可切换六个场景、拖动旋转、滚轮缩放、保存截图。`Local view` 是第一张相机附近的局部视角，`Whole cloud` 显示更大范围。
- **`{scene}_8views_518.ply`**：六个真实彩色点云，每个约 35.8 万点；可以导入支持 PLY 的三维软件。坐标是相对尺度，不是米。
- **`office_orbit.gif`**：同一个点云随视角旋转的动画，可用于电子海报或展示页。

PLY 是**点云，不是封闭、带纹理的三角网格**。未进行补洞、Poisson meshing、纹理烘焙或表面质量评价。现在的三维成果与深度/相机评测是相符的，但不应称为已经完成高质量完整场景重建。

大体积点云、内嵌点数据的 HTML 和动画保留在本机 `outputs/`，不进入 Git；本目录的小型海报图片、PDF、来源记录和导出代码可在 GitHub 共享。

## Geometry and display protocol

- Geometry uses the saved predicted optical-axis depth, predicted intrinsics and predicted world-to-camera matrices. RGB uses exactly the formal letterbox preprocessing; padding is excluded.
- Every second pixel in each axis is back-projected from **all eight input images**. Finite positive depth is required. No confidence, GT, cross-view consistency or outlier filtering is applied.
- The first predicted camera defines the display frame. Divide by the median of its valid content depth for display scale. No GT pose/depth alignment is used for clouds.
- All six clouds use the same 12-degree yaw, −5-degree pitch, perspective camera distance and depth-buffered square point splats. The local crop derives from the first view's projected points (1st/99th percentiles with margin). Points outside this crop remain in the PLY.
- The offline viewer deterministically subsamples to at most 120,000 points per scene for interaction and uses circular point splats. The PNG renderer and full PLY contain the larger exported set.
- Ghosting, disconnected geometry and missing surfaces are retained. Moving outside the photographed region can reveal substantial artifacts. The local renders are not evidence of complete or watertight geometry.
- The depth/error panels use the **existing frozen** shared scale from the three query images, the common 518 evaluation grid and the same GT masks. Depth colors share a range within a scene; error colors span 0–0.5, saturating above 0.5. Missing GT is gray. This scale alignment is used only for depth evaluation, never to construct the point clouds.
- All examples use seed 0, with no best-seed selection. The gallery includes all six scenes. The budget panel deliberately includes a favorable scene and the scene-level exception; the detail panel is an illustration from `relief`. These are post-hoc illustrations, not new held-out evidence.

[Provenance](provenance.json) records configuration IDs, source-prediction hashes, PLY hashes, coordinate normalization, rendering parameters and exact metrics used in the figures.

[Validation](validation.json): six clouds agree with the pinned official back-projection implementation (maximum sampled coordinate difference approximately 1.13×10⁻⁷); PLY/source hashes and viewer buffers checked, JavaScript syntax checked, PNG/PDF figures visually inspected. Interactive browser testing remains pending because the browser tool blocks local file URLs; open the HTML locally to check the interaction.

## Reproduce on the prepared Linux environment

```bash
PYTHONPATH=.linux-deps:.data-deps /home/junchif/miniconda3/envs/learning3d/bin/python scripts/export_poster_visuals.py
```

Requires the original local RGB images and saved `outputs/formal_v1` predictions. Uses NumPy, Pillow and Matplotlib; no GPU inference, new checkpoint or rendering package is required.

Suggested English caption:

> Qualitative VGGT predictions on six ETH3D scenes. Colored points are back-projected from predicted depth using predicted cameras and input RGB (8 views, input canvas 518×518, seed 0). We show local views of the unmeshed point clouds without GT alignment or geometric cleanup. Point-cloud appearance is illustrative; quantitative conclusions use the fixed-query depth and camera evaluation.
