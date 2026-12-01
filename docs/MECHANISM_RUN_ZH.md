# 机制实验的复现入口

本实验是冻结 VGGT 的推理对照，不更新权重。方案与论文依据见
[MECHANISM_PROTOCOL.md](MECHANISM_PROTOCOL.md)。原始正式实验与 Chamfer 代码均保持不变。

在已有 Linux `learning3d` 环境、项目根目录运行：

```bash
export PYTHONPATH=.linux-deps:.data-deps
PY=/home/junchif/miniconda3/envs/learning3d/bin/python
$PY scripts/run_mechanism.py prepare
$PY scripts/run_mechanism.py run --split development
$PY scripts/run_mechanism.py run --split evaluation
$PY scripts/analyze_mechanism.py
$PY scripts/check_mechanism_results.py
```

`prepare` 已存在时只核对冻结记录，不覆盖。`run` 自动跳过已完成配置；
同一实验目录有互斥锁。查看进度：

```bash
$PY scripts/run_mechanism.py status
```

本机原始预测、计时、日志及 GT 特征对应点在 `outputs/mechanism_v1/`；
可共享的统计、冻结凭据、对照表和海报图在 `results/mechanism_v1/`。
模型、照片和大型预测不上传 GitHub。

不需要 GPU 就能检查已发布结果：

```bash
python scripts/check_mechanism_results.py
```

四项特征网格测试需安装 PyTorch，可在本机 Linux 运行：

```bash
$PY -m unittest discover -s tests -p 'test_mechanism_hooks.py' -v
```

注意：4×504 与 9×336 的图像 patch token 数相同，但特殊 token、逐图注意力
成本和实测时间不同，因此这组只称“相同图像 token 数对照”。原来的实测时间
预算结论仍以旧结果中的预算比较为准。
