# 第 3/4 项评价约定：论文核查与采用记录

2026-12-01 更新：用户另行指定 Chamfer 为三维主指标，已对保存预测完成 [共同 query 几何评价](CHAMFER_PROTOCOL.md)，见 [三维结果](CHAMFER_RESULTS_ZH.md)。以下是原深度/相机评价的历史依据；新增评价仍不等于完整场景表面覆盖。

日期：2026-11-29。用户指示：“3和4符合现有论文用的标准吗，符合就可以用”。核查结论：两项的研究口径均有直接先例，可以采用；现有 pilot 还不能称为某篇论文完整 benchmark 协议的复现。

## 第 3 项：以模型前向时间为主预算

[SGAR §4.1–4.2](https://arxiv.org/html/2611.26493v1#S4.SS1) 在同一 GPU 上计时完整前向，排除图片加载和预热，并按前向时间确定固定预算可容纳的视图数。因此用模型推理时间研究计算分配是已有做法，不要求把磁盘读图速度纳入主预算。

需要区分：[VGGT §5 / Table 9](https://arxiv.org/html/2503.11651v1#S5) 的运行时间/显存表只统计 feature backbone，并另述输出 heads 的成本；它和完整前向不是同一口径。不能把本机数值直接与该表比较。

采用约定：

- 主预算统计固定 backbone + camera head + depth/confidence head 的完整前向；各配置使用同一模型、精度、实现和 heads。
- 正式计时边界为输入已在 GPU 到所需 GPU 输出完成；预热、同步后重复测量，报告中位数及波动、峰值显存。预热/重复次数属于本项目设置，不宣称论文统一规定为 1/3 次。
- 单列输入传输和原始图片读取/缩放耗时，同时给出明确定义的 pipeline 耗时。不能把缺少 CPU 返回、融合、导出的和式叫作完整服务端到端延迟。
- 如果以后添加配置选择器，它的试跑或匹配开销必须纳入对应方法预算。
- 具体预算秒数只由开发场景校准，在查看正式评价场景结果前冻结。

**实施状态：** v2 runner 已拆分 GPU 前向、输入传输和 CPU 返回，重新测量开发集。历史 pilot 的 `inference_seconds` 包含 CPU tensor → GPU 传输，`pipeline_seconds` 为预处理一次 + 该时间中位数；这些数据保持原定义。新协议见 [FORMAL_PROTOCOL.md](FORMAL_PROTOCOL.md)。

## 第 4 项：深度为主、相机评价同时报告

[ReDT Table 2 / Table 4](https://arxiv.org/html/2610.25517v1#S4) 报告深度 AbsRel、delta1.25，以及相机 AUC@30；Table 4 也在 ETH3D 上列出 AbsRel。说明这些指标可用于几何预测研究。[SGAR §4.1](https://arxiv.org/html/2611.26493v1#S4.SS1) 使用序列共享尺度的深度评价，以及相机 AUC@5 / AUC@30。[VGGT §4.1](https://arxiv.org/html/2503.11651v1#S4.SS1) 同样报告相机 AUC@30。

采用约定：

- 深度主指标为 AbsRel，辅助报告 delta1.25；使用相同 query 像素、有效 GT 掩码和每组共享尺度，禁止逐图单独对齐掩盖跨图不一致。
- 当前尺度公式明确为 `median(GT/prediction)`，跨三个 query 的全部有效像素计算。共享尺度原则有先例，但上述论文文字不能证明其具体求尺度公式与本实现完全相同；不做未经验证的协议等同宣称。
- 相机必须补充标准形式的 AUC@30 和 AUC@5，并保留旋转/平移方向角误差作为诊断；不能只把均值角误差表称为 VGGT 的标准 AUC 评价。AUC 汇总、平移方向约定及数值实现需在正式运行前核对、测试和记录。
- 相同三个 query、自己的场景划分及公共 518 评价网格属于本项目为数量/分辨率公平性设定的受控协议。使用标准指标不意味着可以直接对比论文表中的绝对分数。

**范围边界：** [VGGT §4.2–4.3](https://arxiv.org/html/2503.11651v1#S4.SS3) 在 DTU / ETH3D 的重建评价还使用点云 Accuracy、Completeness 和 Overall/Chamfer distance。因此目前的任务应称为多视图深度/相机几何预测；若要主张完整重建更准确或覆盖更完整，必须增加这些表面/点云指标。用户原第 4 项建议已明确该范围，此处据此采用，不自动扩展为表面重建实验。

**实施状态：** v2 已增加 AUC，并与 [VGGT 官方固定版本](https://github.com/facebookresearch/vggt/blob/4b8be14b574b58c91ecd699122daf3d8004901d4/evaluation/test_co3d.py)独立比较：44 组历史有效预测的 AUC@5/@30 完全一致。官方使用 `T_i inverse(T_j)`、符号不敏感的平移角和 1 度分箱累计均值，不是连续梯形积分。原带方向角误差作为单独诊断保留。证据在 `results/preflight_20261129/auc_reference.json`；历史归档未覆盖。
