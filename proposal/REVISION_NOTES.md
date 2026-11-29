# 按教授反馈修订项目：判断与执行说明

> 历史说明：这是上一版“相关性与几何收益”方向的修订记录。用户随后选择了数量/分辨率预算分配方向；当前计划见 `main.tex` 和 `docs/EXPERIMENT_SETUP.md`，上一版正文已保存在 `archive/main_relevance_utility.tex`。

修订日期：2026-11-28。`main.tex` 是新版本；原稿与原参考文献保存在 `archive/`。本次修改研究设计和 proposal，没有开始完整实验。

## 评价

原项目符合课程“3D 与学习相关”的基本范围，但不足以有力回应教授对研究深度的要求。冻结预训练模型本身没有问题：有清晰假设、有效对照和真实几何评价的经验研究完全可以成立。薄弱点是先决定用一个 diversity + overlap 启发式，再验证是否比 random 好；这容易成为方法调参和工程集成，尚未说明哪些未知问题值得研究。

本地 `L07a_Projects.pdf` 第 10、13、14 页强调探索、能带来理解的实验，以及有建设性目标的复现；并不要求每个项目训练新网络。第 16 页要求 proposal 为 2–4 页、单栏、10pt；第 21 页要求披露 AI 使用并保留学生自己的学习与贡献。新稿按这些要求组织。

教授关于 VGGT 的批评应接受。官方模型支持从少量到数百张图像；本机只有 8GB 显存是实验条件，不足以证明“只能选 3/5/8 张”是重要研究问题。更不能把 all-view 在某台机器上 OOM 当作选图方法在质量上获胜。

**建议保留 view selection 的主题，但更换中心问题、主要模型和核心评价。单纯复现 RobustVGGT 或把它加入旧表格还不够。**

## 新中心问题

英文题目：**Which Views Actually Help? Testing View Relevance against Geometric Utility in VGGT**

中文理解：**模型认为相关的照片，是否真的有助于三维重建？**

例子：一张与参考图几乎一样的照片可能得 0.9 分，删除后深度几乎不变；一张视角较远的照片可能只得 0.6 分，但删除后共同目标视图的深度变差。这是需要实验验证的假设，不是已得到的结果。

| 教授提出的问题 | 本次具体修改 | 应交付的证据 |
| --- | --- | --- |
| 只是预设 heuristic | 将 heuristic 降为对照/诊断工具；主实验逐张删图并重新推理 | relevance 与实际误差变化的散点图、分条件相关性、误删有用图的比例 |
| 科学问题与 research bet 不明确 | 写出三个问题及反证条件：分数是否对应收益；几何支持能否挽回误删；筛选是否值得成本 | 同数量随机恢复、相关性 top-k、固定目标像素上的几何对照 |
| 多视图模型能处理数百张 | 改用 VGGT；强制包括 all-view；将 k 作为控制变量 | 同分辨率的质量—总时间/显存曲线，包含全部候选输入 |
| 实际意义不足 | 从“少用几张”改为“输入质量、几何收益和筛选代价是否一致” | 干净冗余、干净宽视角、混入无关图三类条件的差异 |

## 三个问题怎样被检验

### Q1：相关性是否能够预测几何收益？

固定三张目标图 Q，所有方法都保留、评价这三张图。对每个 context j 比较：

`u_j = 删除 j 后的固定目标深度误差 − 完整集合的固定目标深度误差`

正值表示 j 在这个集合中确实有帮助。实际前向重新计算，不能用 confidence 或 cosine 代替重建质量。r 与 u 的关系分别在冗余图、较宽视角图、跨场景干扰图中分析。近零差异不能强行标成有效或有害；其容差先在 pilot 上规定。该结果只说明当前上下文中的删除效应，不是照片的永久价值或全部视图组合的最优选择。

如果高相关性稳定对应高收益、低分剔除几乎没有损害，则“相关性不是好代理”的 research bet 不成立，仍应如实报告。

### Q2：能否识别被错误拒绝的有用图？

对论文方法拒绝的图，检查其是否与保留图存在经 RANSAC 验证的 SIFT 匹配，再尝试恢复至多两张有几何支持的图。这个小改进只用于检验一个明确解释。必须同时比较恢复同样数量的随机图、同样最终张数的 relevance top-k，以及全部输入。

如果收益只是“多用了两张图”，随机恢复也会获得类似改善；此时不能把收益归因于我们的几何判断。重复纹理或弱纹理导致错误恢复，也是必须分析的失败模式。匹配支持只是一种代理，不保证有效重叠。

### Q3：质量改善是否值得付出的成本？

计算预处理、特征、匹配、首次 VGGT、筛选后 VGGT 的完整成本。RobustVGGT 的内部特征筛选需要先处理全候选池，因此它并不能解决首次全池前向就 OOM 的问题。提升质量而增加时间可以成立，但需报告交换关系；不能只报告第二次前向变快。

## 为什么不把 anchor、多图有害或新训练网络作为主贡献

截至本次检索，已有工作覆盖了部分自然扩展：

- [VGGT](https://arxiv.org/abs/2503.11651)：支持大规模多视图输入，应作为强基线。
- [RobustVGGT](https://arxiv.org/abs/2512.04012)：已有内部表示筛选干扰图方法，本次复现作为研究工具。
- [Diversity-aware View Partitioning](https://arxiv.org/abs/2607.01885)：已研究冗余视图、视角分布和多图组织。
- [FreeView](https://arxiv.org/abs/2610.33656)：已处理参考图选择、自适应筛选，以及保留有用视图与拒绝干扰图的权衡。

因此，不能声称首次发现“更多图片不一定更好”，也不能把自动选 anchor 单独包装成原创。我们选取的贡献是有限范围内的测量、控制实验与机制检验；没有完成穷尽的文献证明，也不承诺该问题从未被研究。FreeView 可作为优先扩展对照，未实现前不声称优于它。

训练一个小型 utility predictor 可以成为后续方向，但目前不应为满足“ambitious”而仓促加网络。少量场景上拟合会增加数据泄漏和过拟合风险，同时拖延真正必需的几何评价。

## 规模与评价为何调整

核心骨干改为已经跑通的 VGGT。主要数据改为 ETH3D，因其公开训练场景提供图像、相机、扫描和真实深度；无需同时搭建 DUSt3R 的全局对齐与 DTU 完整表面评价。DTU/DUSt3R 没有被否定，只是降为资源允许后的扩展。

拟用两个校准场景（pipes、courtyard）和四个独立评价场景（office、terrace、relief、playground）。这些来自 ETH3D 官方 training split，所谓 held-out 仅相对本项目调参而言，不意味着不曾进入 VGGT 的训练数据。数据和场景名单须在观察比较结果前核验、冻结。

第一组核心量：四场景 × 三种输入条件 × 三固定 seed = 36 个 pool；每池八张图，包括三个固定 query 和五个 context。完整集合加五次删图共 216 次前向，另计方法比较、数据准备和几何评价。这个计数不是已运行数量，也不是对总耗时的承诺。

输入数进一步测试 5/8/12，并在共同分辨率能容纳时纳入完整场景。八张图用于可解释的受控测量，不代表模型只能处理八张。若无法完成更大池实验，结论必须限制在已测规模。

主指标为固定 query 上的真实深度 AbsRel，同时检查固定 query 相机对的相对旋转、平移方向。每次重建只拟合一个跨 query 共享的正尺度，不做每张图独立校正。所有比较使用相同像素 mask，不能通过丢弃难图来改变评价分母。完整场景表面 coverage/completeness 未评价前，不能用深度或保留张数替代。

## 当前证据与实施顺序

已经完成的是同一组五图在 224/518 宽度下的 smoke test，以及特征分数的四项检查。两次均正确剔除该例的两张干扰图；没有真实几何，不能支持新 proposal 的主假设。

本地课程材料写的是约 12 月 2 日 poster、12 月 9 日 report；这里只据该文件安排，若教师后来改期应以课程最新通知为准。以 11 月 28 日为起点，原来的八周进度表已不适用。

1. 首先建立真实深度/相机评价并通过坐标、尺度、有效像素检查；同时验证八图的显存。
2. 先做两个 pilot 场景的 score–utility 图，冻结参数与数据清单。
3. 完成四场景的核心删图及同数量恢复对照。
4. 余量优先用于输入数量与 anchor 的敏感性，再考虑其他骨干/数据集。

**能否满足课程深度，取决于最终证据。** 只有示例图或“一种 heuristic 稍微更好”仍不够；有严谨对照的负结果可以有研究价值，但不能预先保证教授认可或评分。

## 可供用户转述给教授的英文说明

> We agree that a fixed few-view heuristic is not a sufficient motivation given the capabilities of models such as VGGT. We have revised the project to study whether internal view-relevance scores predict actual geometric utility. We will measure leave-one-view-out changes on a fixed set of query views, separate redundancy from unrelated distractors, and test whether geometric support can recover useful views rejected by a relevance filter. All-view VGGT and count-matched controls are required baselines, and we will include the full scoring and reconstruction cost. Our intended contribution is a controlled empirical analysis and a falsifiable intervention, rather than a claim of a new foundation model or the first view-selection method.

这段说明仅供你审阅和转述；未代你发送任何消息。
