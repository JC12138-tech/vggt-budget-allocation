# Linux setup

实验运行于 Linux。当前主机使用 WSL Ubuntu 和已有 `learning3d` conda 环境。代码在 D 盘共享工作区，Linux 通过 `/mnt/d/.../Project` 访问；未搬到 Linux home，也未修改系统 Python。

## 当前主机

在 WSL 项目根目录：

```bash
export PYTHONPATH="$PWD/.linux-deps:$PWD/.data-deps${PYTHONPATH:+:$PYTHONPATH}"
TASK_PYTHON=/home/junchif/miniconda3/envs/learning3d/bin/python
"$TASK_PYTHON" -m vggt_budget doctor
"$TASK_PYTHON" -m unittest discover -s tests -v
```

`.linux-deps/` 是推理局部依赖，`.data-deps/` 包含 py7zr 1.1.4、pycolmap 4.2.1 和固定 NumPy 1.26.4；均不提交 Git，未修改 conda 环境。组员按新环境说明自行安装。在 PowerShell 项目目录也可启动：

```powershell
wsl -d Ubuntu --cd "$PWD" -- env PYTHONPATH=.linux-deps:.data-deps /home/junchif/miniconda3/envs/learning3d/bin/python -m vggt_budget doctor
```

已测试：Python 3.10.21，torch 2.4.1+cu121，torchvision 0.19.1+cu121，NumPy 1.26.4，Pillow 12.3.0，safetensors 0.5.3，huggingface_hub 0.28.1，einops 0.8.1。GPU 为 RTX 4060 Laptop 8GB。

## 组员的新环境

先接受 GitHub 协作邀请，使用自己的 GitHub 登录信息克隆：

```bash
git clone https://github.com/JC12138-tech/vggt-budget-allocation.git
cd vggt-budget-allocation
git checkout experiment/eth3d-pilot
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e '.[inference,data]'
python scripts/bootstrap.py --weights
python -m vggt_budget doctor
python -m unittest discover -s tests -v
```

驱动需支持所选 CUDA 版本，GPU 需支持 BF16。其他硬件可先跑 CPU 测试；改变精度必须作为不同实验设置记录。权重约 5GB，数据另计。原 VGGT-1B 非商业许可证与上游源码许可证适用。

## Smoke 与显存

按 README 的 demo 命令运行，`--limit 1` 仅运行一个配置。使用新的输出目录。产物为 metadata、固定 plan、逐配置 JSONL、预测 `.npz` 和像素变换记录。

无 GT 演示的 `pose_status` / `depth_status` 应为 `not_available`；不能用 confidence 替代真值。

历史 smoke 会按剩余显存调整 cap；正式 v2 固定 6.25GiB，不足则停止。正式配置统一采用经过数值核对的 head-tap 缓存修复，并重新测量成本。当前容量不是现代 VGGT 的绝对上限。

本机正式实验使用 [简单启动说明](RUN_FORMAL_ZH.md)：在 Windows 项目目录运行 `.\Run-Formal.cmd` 仅检查，`.\Run-Formal.cmd run` 才开始。直接在 WSL 中也可使用上述环境变量与 Python 路径执行 `scripts/formal.py check` / `run` / `status`。冻结配置和数据均需预先准备。冻结记录对应本机绝对路径和硬件；组员先复核代码/数据，不直接覆盖此记录来混跑其他硬件成本。
