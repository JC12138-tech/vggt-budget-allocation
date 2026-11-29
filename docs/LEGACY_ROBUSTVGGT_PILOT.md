# Which Views Matter? — RobustVGGT feasibility pilot

本目录已完成 **RobustVGGT-F 的五图可行性试跑**。2026-11-28 根据教授反馈，`proposal/main.tex` 已改为 **Testing View Relevance against Geometric Utility in VGGT**：研究相关性分数与实际几何收益的关系，纳入 all-view 基线与受控删图实验。修订说明见 `proposal/REVISION_NOTES.md`，原稿在 `proposal/archive/`。完整实验尚未开始。

同日新增候选方向评估：[图片数量与输入分辨率的预算分配](../proposal/VIEW_RESOLUTION_FEASIBILITY.md)。已完成 7 组可运行配置的容量测试（每组预热后测量 3 次），包括 14 张 336×336 和 4 张 518×518；详见 `outputs/budget_feasibility/profile.json`。这些演示图没有几何真值，仅验证运行成本，尚不能判断哪种分配质量更好；该评估尚未替换现有 proposal。

## 本次实测结果（2026-11-28）

两种尺寸均完成混合输入、筛选后输入、干净 oracle 的三次前向，均保留 3 张喷泉图并拒绝 2 张干扰图。阈值一直固定为论文的 0.65，没有根据结果调整。

| 预处理后尺寸 | 混合输入显存峰值 allocated / reserved | 混合输入前向 | 筛选后前向 | 两次前向合计 |
| --- | --- | --- | --- | --- |
| 168×224 | 4.54 / 4.64 GiB | 0.69 s | 0.17 s | 0.86 s |
| 392×518 | 5.45 / 6.18 GiB | 1.78 s | 0.69 s | 2.47 s |

518 版本最后一层分数：anchor 0.938，两张干净 context 为 0.915 / 0.880，两张干扰图为 0.639 / 0.623。0.639 接近阈值，尚不能断言阈值在其他场景和 anchor 上稳定。模型加载约 19 秒，另计。时间和显存的测量范围见下文。

4 项数学/边界测试在 Windows CPU 和 Linux learning3d 环境均通过。可行性判断：**可在本机开始小规模实验；完整候选池显存、固定 k 的效果和真实几何精度仍未验证。**

## 运行环境

- Windows 主机的 Ubuntu WSL2；复用 `/home/junchif/miniconda3/envs/learning3d/bin/python`。
- Python 3.10.21，PyTorch 2.4.1+cu121，RTX 4060 Laptop 8GB。
- 缺少的 `huggingface_hub==0.28.1`、`safetensors==0.5.3`、`einops==0.8.1` 及依赖放在 `.linux-deps/`，未修改原 conda 环境。
- `external/RobustVGGT`：作者公开源码，固定 commit `a1dd6310c9447ca6d25cf4efbd5c46fb625d8a58`，未改动。
- `checkpoints/VGGT-1B/model.safetensors`：Meta 公开 VGGT-1B 权重，5,026,367,224 bytes，revision `860abec7937da0a4c03c41d3c269c366e82abdf9`。不训练模型。

在项目根目录的 PowerShell 中运行（不依赖 WSL 默认启动目录）：

```powershell
wsl -d Ubuntu --cd "$PWD" -- env PYTHONPATH=.linux-deps /home/junchif/miniconda3/envs/learning3d/bin/python -m unittest discover -s tests -v
wsl -d Ubuntu --cd "$PWD" -- env PYTHONPATH=.linux-deps /home/junchif/miniconda3/envs/learning3d/bin/python -u -m pilot.run --size 224
wsl -d Ubuntu --cd "$PWD" -- env PYTHONPATH=.linux-deps /home/junchif/miniconda3/envs/learning3d/bin/python -u -m pilot.run --size 518
```

如果已在 WSL 项目目录，可直接运行：

```bash
PYTHONPATH=.linux-deps /home/junchif/miniconda3/envs/learning3d/bin/python -u -m pilot.run --size 518
```

重复同一命令会更新相应尺寸的输出；可用 `--output outputs/pilot/my_run` 保留新运行。

## 试跑设计与实现边界

选用作者 `examples/trevi` 中的 `1.jpeg, 3.jpeg, 6.jpeg, 12.jpeg, 14.jpeg`，按此顺序输入。前三张为喷泉，后两张为地下遗址和万神庙；标签来自人工视觉判断，仅用于本次小样本检查。第一张喷泉为指定 anchor。这不是随机抽样、没有真实几何，不能代表总体成功率。

按论文 Algorithm 1 提取最后一层 global 分支的 patch tokens，排除 camera/register tokens，逐 token L2 归一化，计算 anchor 与各图全部 patch 对的平均余弦相似度。固定阈值 0.65，并强制保留 anchor。源码见 `pilot/scoring.py`。

实现用「归一化 token 的均值之间的内积」精确替代完整相关矩阵，避免分配 T×T 矩阵。**均值向量不能再次归一化**。单元测试与显式全配对公式对照，另检查阈值边界、anchor 保留及异常输入。

三次前向分别为：五图混合输入；筛选后的输入；三张干净图的 oracle 参考。保存所有 24 层的分数，便于检查最后一层是否更能区分干扰图。没有实现注意力版本及融合版本；作者现有 demo 的默认融合配置与本试跑不同。

与原始设置的区别：

- 只有一个五图样本，不能对比论文 benchmark 表格。
- 224 版本在作者 crop/pad 预处理后额外缩小；518 版本使用作者默认预处理，实际张量为 392×518。
- 模型权重 FP32，aggregator 使用 BF16 autocast，camera/depth heads 使用 FP32。
- 不使用 point/track heads；从预测 depth 和 camera 得到点云。其权重加载核对后移除，节约显存；未修改所使用的 aggregator/camera/depth 参数。
- depth head 每次处理一帧；其四个输入层保留，其他层输出在打分后释放。
- 时间从图像上 GPU 开始，包含 aggregator、可选打分、camera/depth heads 和同步；不含模型加载、磁盘读取、保存和 CPU 点云转换。单次测量，无 warm-up，不能作为正式性能 benchmark。
- 显存为 PyTorch `max_memory_allocated`/`max_memory_reserved`，不含桌面及其他进程；不是整机 GPU 总占用。

## 输出与验收

`outputs/pilot/size_224/` 和 `outputs/pilot/size_518/` 各包含：

- `results.json`：实际状态、版本、输入哈希、逐图分数、保留列表、时间与显存。
- `pilot_summary.png`：输入图、每层分数、最后一层筛选结果。
- `layer_scores.csv`：可重绘的全部 24 层分数。
- `noisy.npz`、`filtered.npz`、`clean_oracle.npz`：depth、confidence、world-to-camera 外参、内参、预处理图像。
- 同名 `.ply`：由深度反投影的彩色点云，供可视化。使用各次输出的置信度中位数截断并等步长采样；**这些点云和置信度不能充当几何准确率指标**。完整预测保存在 NPZ。

没有真实 camera/depth/mesh，因此本次不输出 ATE、Chamfer、DTU accuracy/completeness，也不宣称重建精度提高。若筛选只剩一张图，脚本明确记录 `insufficient_views`，不会补回低分图伪装成功。

## 早期结合方案（已被教授反馈后的修订替代，尚未实施）

以下保留试跑时的初步思路供追溯。当前研究设计以 `proposal/main.tex` 和 `proposal/REVISION_NOTES.md` 为准，主骨干改为 VGGT、主评价数据改为 ETH3D。

推荐问题：**固定输入张数时，先去掉不相关图像，再选择有差异的视图，能否改善重建？**

1. 保留原项目的 Random、Index-uniform、Diversity-only、Overlap + diversity 四种选择器，以及冻结 DUSt3R 重建设置。
2. 增加 RobustVGGT 特征筛选作为前处理，再从保留池里做 diversity selection。先只研究 k=5、两个 pilot 场景；确认资源和几何评价正常后，再决定八个评估场景与 k=3/8。
3. 单独保留一个 VGGT→筛选→VGGT 的复现实验，避免把「VGGT 特征给 DUSt3R 选图」误称为原论文方法。
4. RobustVGGT 是可变数量的 anchor 条件筛选器；它本身不等于固定 k 选图。保留数不足 k 的情况需预先规定并报告，不能静默补回干扰图。固定 k 对照应使用相同候选池、相同最终骨干、相同 k。
5. 为构造异常视图实验，在相同 DTU lighting 条件下加入其他场景图片；干净 DTU 与混合池分开评估。不要把同场景低重叠图简单标成无关图。
6. 使用指定 anchor 的核心复现与自动选 anchor 的扩展分开；不使用真实相机或测试场景标签辅助选图。
7. VGGT 需要先联合处理候选池，本机能跑五图不代表能处理完整 DTU 候选池。完整阶段应先做候选数/分辨率的显存测量，记录筛选的全部成本；将大池拆批会改变跨视图特征，不能视作无差别优化。

若筛选在干净候选池没有收益，或额外开销过大，这同样是原选图主题值得报告的结果。完整实验需增加真实几何评估、固定 pilot/test split、随机种子和失败案例分析。

## 来源

- [论文与补充算法](https://arxiv.org/html/2512.04012v1)
- [作者源码](https://github.com/cvlab-kaist/RobustVGGT)
- [VGGT 权重](https://huggingface.co/facebook/VGGT-1B)
- 本地 `proposal/main.tex`：按教授反馈修订的研究设计；原固定预算选图稿保存在 `proposal/archive/`。

本试跑代码与说明由 AI 辅助完成；最终报告应按课程要求披露，并由项目成员核对方法和解释实验。
