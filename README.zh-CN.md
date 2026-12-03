<div align="center">

<img src="latentdelta_github_cover_2560x1280.png" alt="LatentDelta — 预测细胞对扰动的响应" width="100%">

# LatentDelta

**在全新的细胞背景中预测已知扰动引起的细胞响应。**

[![CPU tests](https://github.com/LWANNNNN/LatentDelta/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/LWANNNNN/LatentDelta/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/pytorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)
[![Version 0.1.0](https://img.shields.io/badge/version-0.1.0-blueviolet?style=flat-square)](CITATION.cff)

[English](README.md) · [简体中文](README.zh-CN.md)

</div>

> **2026 Virtual Cell Challenge。** 本项目在备赛 2026 Virtual Cell Challenge 期间开发。该竞赛的任务是预测细胞在训练阶段从未出现过的细胞背景下如何响应扰动。这里发布的是一份研究预览版：可复现、有测试，并且清楚说明它不主张什么。

LatentDelta 用来预测细胞群体在一个从未见过的细胞背景中如何响应某个扰动。它把两部分组合起来：一个计数型变分自编码器（VAE）负责学习细胞状态空间，一个条件网络负责为每个正常输入细胞预测潜在变化量 Δz。训练使用**非配对**的正常细胞群体与扰动细胞群体，因此不需要逐细胞配对的前后快照——而绝大多数扰动数据集根本提供不了这种配对。

你只需要准备三样东西：自己的计数矩阵、细胞元数据，以及数值化的扰动描述符。数据校验、两阶段训练、评估和预测导出都由 LatentDelta 负责。仓库不附带任何生物数据集、预训练权重或外部 embedding。

## 目录

- [安装](#安装)
- [快速开始](#快速开始)
- [工作原理](#工作原理)
- [准备你的数据](#准备你的数据)
- [训练、验证与测试](#训练验证与测试)
- [预测新的细胞背景](#预测新的细胞背景)
- [配置与目录结构](#配置与目录结构)
- [验证范围与局限性](#验证范围与局限性)
- [常见问题](#常见问题)
- [引用](#引用)
- [许可证](#许可证)

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
```

需要 Python 3.10 及以上（测试环境为 3.11）。跑通人工合成示例用 CPU 就够了；面对真实规模的基因轴和群体训练时建议使用 CUDA GPU。

<details>
<summary><b>其他安装方式</b>（conda / CUDA / H5AD）</summary>

```bash
# conda
conda env create -f environment.yml
conda activate latentdelta
```

如需 CUDA，请先从 [pytorch.org](https://pytorch.org/get-started/locally/) 安装与你的驱动匹配的 PyTorch，**然后**再安装本包。

可选的 H5AD 输入支持：

```bash
python -m pip install -e '.[h5ad]'
```

</details>

## 快速开始

在仓库根目录运行完整的 CPU 示例：

```bash
bash scripts/smoke.sh outputs/demo
python -m pytest -q
```

这个脚本会生成小规模人工细胞群体，完成预处理、两个网络的训练、验证集与测试集评估，并导出预测结果。全程不下载任何数据。

> 示例里的训练预算很短，目的是把代码路径走通。它证明软件能跑，不说明任何生物预测准确性。

同样的步骤也可以分开执行：

```bash
python examples/make_synthetic.py --output outputs/demo_manual

latentdelta run      --config outputs/demo_manual/config.yaml
latentdelta evaluate --config outputs/demo_manual/config.yaml --split val  --output outputs/demo_manual/validation
latentdelta evaluate --config outputs/demo_manual/config.yaml --split test --output outputs/demo_manual/test
latentdelta predict  --config outputs/demo_manual/config.yaml \
  --query outputs/demo_manual/query --target target_a --output outputs/demo_manual/prediction
```

每次运行请换一个全新的输出目录：预处理数据、导出目录和已拟合模型都有防覆盖保护。命令行传入的是 shell 路径；**YAML 内部**的路径则相对于该 YAML 文件解析。

## 工作原理

```mermaid
flowchart LR
    A["正常细胞<br/>计数矩阵 + 基因测量掩码"] --> B["log 归一化"]
    B --> C["VAE 编码器<br/>均值 z"]
    P["扰动描述符<br/>+ 目标 ID"] --> E
    C --> D["标准化 z"]
    D --> E["条件残差 MLP"]
    E --> F["潜在变化 Δz"]
    F --> G["相对解码<br/>decode(z + σ·Δz) − decode(z)"]
    C --> G
    G --> H["期望计数<br/>还原输入细胞文库大小"]
```

**第一阶段——学习细胞状态。** 用负二项重建损失加 KL 正则训练计数 VAE。权重由训练家族**内部**的重建留出集选出。可选的正常细胞池会以加权形式参与重建。

**第二阶段——学习扰动响应。** 冻结 VAE，训练条件变化网络。监督信号通过平均表达、倍数变化、错误目标对比损失和能量距离来比较预测群体与观测群体，并附带变化幅度惩罚。这里不假设存在真实的单细胞变化标签。

| 阶段 | 命令 | 训练对象 | 目标函数 |
| :--- | :--- | :--- | :--- |
| 1 | `train-vae` | 细胞状态上的计数 VAE | 负二项重建 + KL |
| 2 | `train-response` | 条件 Δ 网络（VAE 冻结） | 伪批量、倍数变化、错误目标对比、能量距离 |

由于解码是相对的，当预测变化量为零时，输出会精确还原观测到的正常背景——重建误差被抵消，而不会泄漏进预测结果。预测一次前向传播即可完成。

延伸阅读：[方法与损失](docs/METHOD.md) · [数据准备](docs/DATA.md) · [参考文献与许可](docs/REFERENCES.md)。

## 准备你的数据

把数据整理成这样的目录结构：

```text
input/
  counts.npz       # SciPy CSR，细胞 × 基因；原始非负整数计数
  obs.csv          # 每行计数对应一行元数据
  genes.txt        # 与矩阵列顺序一致的唯一基因名
  features.npz     # Unicode `targets`，float `features` [targets, dimensions]
  masks.npz        # 可选，二值 CSR；1 表示该基因被测量
```

`obs.csv` 需要包含以下列：

```csv
cell_id,context,family,batch,perturbation,split
cell_001,line_A,family_A,library_1,non-targeting,train
cell_002,line_A,family_A,library_1,GENE_A,train
cell_003,line_B,family_B,library_2,non-targeting,val
cell_004,line_B,family_B,library_2,GENE_A,val
```

`context` 标识一个细胞背景；`family` 把必须在 train/val/test 之间保持同侧的相关背景或供体归为一组；`batch` 标识一次配对的实验文库。每个响应组都需要同一 context、batch 和 split 下的对照细胞。默认每组最少 32 个细胞。每个目标都必须有训练响应——仅有描述符无法实现未见目标预测。

> **只接受原始计数。** 请保留整数计数，不要写入归一化或 log 转换后的值。未被测量的基因需要掩码为 0——它们不是"测得为零"。写数据之前，请按你的实验方法完成质量过滤。

数值目标描述符可以是按相应条款取得的基因 embedding，也可以是用于简单基线的 one-hot 向量。特征维度由你提供的数组推断。

可选的 `split=adapt` 行只能包含正常对照细胞。启用 `vae.use_adapt_controls` 后，它们会参与重建；如果其中包含留出背景的对照细胞，必须说明这是传导式适应（transductive adaptation）。val/test 表达不会被自动读取用于训练。

完整字段说明、掩码语义、QC 建议和 H5AD 转换见 [DATA.md](docs/DATA.md)。

## 训练、验证与测试

把 `configs/default.yaml` 复制成 `configs/my_run.yaml`，然后设置 `data.input`、`data.prepared`、`run.output` 和 `run.device`（`cpu`、`cuda` 或 `auto`）。

```bash
latentdelta prepare        --config configs/my_run.yaml
latentdelta train-vae      --config configs/my_run.yaml
latentdelta train-response --config configs/my_run.yaml
latentdelta evaluate       --config configs/my_run.yaml --split val  --output outputs/my_run/val

# 查看测试集结果之前，先把所有超参数固定下来。
latentdelta evaluate       --config configs/my_run.yaml --split test --output outputs/my_run/test
```

`latentdelta run --config configs/my_run.yaml` 会把预处理和两个训练阶段串起来一次跑完。`configs/auxiliary_controls.yaml` 会启用仅含正常细胞的重建池——使用前请先准备好 `adapt` 行。

VAE 的早停按验证检查次数计，默认每五个 epoch 检查一次。响应拟合默认跑 40,000 次更新，若需要还会延长训练以确保访问到每一个符合条件的训练对照和响应。请按你的数据集和可用算力设置这两处预算——全覆盖延展可能显著增加运行时间。

训练会写出 `vae.pt`、自包含的 `model.pt`、训练历史、覆盖凭证和损失尺度。评估导出逐组记录，以及按 context 均衡的平均表达 MSE、倍数变化 MAE、能量距离和一个恒等基线。四项诊断都是越低越好，恒等基线表示"预测不变的对照"；它们衡量不同性质的指标，**不会**被合成为单一总分。

## 预测新的细胞背景

查询目录需要 `counts.npz`、`genes.txt`，可选 `masks.npz`，可选 `obs.csv`。基因顺序必须与训练时完全一致。

```bash
latentdelta predict --config configs/my_run.yaml --query data/new_context \
  --target GENE_A --output outputs/my_run/GENE_A
```

```python
import torch
from scipy import sparse
from latentdelta.inference import Predictor

model = Predictor('outputs/my_run/model.pt')
x = torch.as_tensor(sparse.load_npz('data/new_context/counts.npz').toarray(), dtype=torch.float32)
mask = torch.ones_like(x)                            # 或换成你的基因测量掩码
predicted = model.predict(x, mask, 'GENE_A')         # 基因轴需与训练一致
```

导出内容包含 `predictions.npz`、`genes.txt`、附注后的 `obs.csv`（若提供）以及 `prediction.json`——一份带模型哈希的凭证。预测值是浮点**期望计数**：非负、按每个输入细胞的文库大小重新缩放，并非整数采样。未训练的目标会被拒绝。

`model.pt` 是一个自包含的推理包——权重、基因轴、目标描述符和训练期潜在统计量都在里面。预测既不需要训练计数矩阵，也不需要源响应文库。

| 产物 | 由谁写出 | 内容 |
| :--- | :--- | :--- |
| `vae.pt` | `train-vae` | 第一阶段 VAE 状态与数据清单哈希 |
| `vae_history.json` | `train-vae` | 逐检查点的重建与 KL 记录 |
| `vae_training.json` | `train-vae` | 已跑 epoch 数、拟合与留出细胞数 |
| `model.pt` | `train-response` | 权重、基因轴、目标描述符、潜在统计量 |
| `response_history.json` | `train-response` | 训练过程中的各项损失与未访问细胞数 |
| `response_training.json` | `train-response` | 更新次数、覆盖延展、未访问细胞数 |
| `loss_scales.json` | `train-response` | 冻结的分半噪声地板值 |
| `groups.csv`、`summary.json` | `evaluate` | 逐组指标与按 context 均衡的汇总 |
| `prediction.json` | `predict` | 目标、细胞与基因数量、模型 SHA-256 |

## 配置与目录结构

| 路径 | 职责 |
| :--- | :--- |
| `src/latentdelta/data.py` | 输入 schema、划分校验、稀疏 minibatch |
| `src/latentdelta/models.py` | 计数 VAE、条件变化网络、相对解码 |
| `src/latentdelta/training.py` | 两阶段损失、均衡采样、覆盖 |
| `src/latentdelta/inference.py` | 预测与验证/测试诊断 |
| `src/latentdelta/cli.py` | 命令行入口 |
| `configs/` | 模型、优化器、损失、设备与路径设置 |
| `examples/` | 人工数据生成器与可选 Slurm 脚本 |
| `tests/` | 工作流、掩码、梯度、数据泄漏与非法输入检查 |
| `docs/` | 方法、数据规范、验证与参考文献 |

在留出的验证家族上调整 VAE 维度、宽度、KL 权重、学习率、组大小、训练预算和响应的各项损失权重。可选的公共成分扣除、L1 变化正则和一致性 L2 默认都为零——只有验证结果支持时才启用。默认随机种子是 42。集群提交参见 [examples/train.slurm](examples/train.slurm)。

## 验证范围与局限性

自动化 CPU 测试覆盖完整工作流与输出深度、家族泄漏、掩码、穿过冻结解码器的梯度、对带响应标签的适应细胞的拒绝、辅助重建以及可选正则项。已安装的 wheel 也曾在源码目录之外完整跑通人工流程。详见[验证范围](docs/VALIDATION.md)。

基于非配对群体损失的负二项 VAE 无法识别单个细胞的唯一因果响应；背景重建得好，也不保证在新背景下预测出正确的响应方向。人工示例不构成任何生物基准性能或普适准确性主张。请在你自己的留出数据上评估，并始终与恒等基线对比。

## 常见问题

**可以用归一化后的表达值吗？** 不行。负二项目标函数要求原始计数。请向数据提供方索取原始计数，或自行设计并验证一套明确的替代方案——不要把归一化值当作计数传入。

**有些基因没被测到怎么办？** 提供测量掩码。同一个 context/batch 必须使用一致的基因面板；基因轴不同的查询会被拒绝。

**能预测未见过的目标吗？** 不能。本实现支持的是已知目标在全新细胞背景下的响应。

**为什么内存不够用？** 调小 `vae.batch`、`response.cells_per_group`、`response.groups_per_update` 或网络宽度。稀疏输入常驻主机内存，而能量距离在群体批次上是二次复杂度。这不是一个能处理任意规模图谱的磁盘流式训练器。

**这是扩散采样器吗？** 不是。条件网络直接预测潜在变化，由非配对表达分布监督。

**能从 checkpoint 续训吗？** 自动续训尚未实现。请使用全新的运行目录，并且只加载你自己产出的 checkpoint。

## 引用

如果 LatentDelta 对你的工作有帮助，请通过 [CITATION.cff](CITATION.cff) 引用。方法层面的参考文献列于 [docs/REFERENCES.md](docs/REFERENCES.md)。

## 许可证

MIT，详见 [LICENSE](LICENSE)。仓库不附带任何数据、预训练权重或 embedding；任何外部资源请按其自身条款获取。依赖库各自保留其许可证，细节见[参考文献与许可](docs/REFERENCES.md)。

## 致谢

本项目为 2026 Virtual Cell Challenge 开发。架构建立在计数数据的变分自编码器以及单细胞扰动建模的既有工作之上，参见 [docs/REFERENCES.md](docs/REFERENCES.md)。
