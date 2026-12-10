# 存储 I/O Trace 生成论文复现

本仓库整理了四篇存储 I/O 工作负载生成论文的复现代码、运行配置、评估记录、生成轨迹和复现说明。完整复现步骤见 [`REPRODUCTION.md`](REPRODUCTION.md)，已完成结果概览见 [`四篇论文复现说明.md`](四篇论文复现说明.md)。

## 复现论文

| 方法 | 论文 | 主要复现数据 |
|---|---|---|
| PPGAN | Lu Pang、Krishna Kant， “Synthetic Data Generation for Storage Trace Augmentation”，ACM Transactions on Storage，DOI [10.1145/3767317](https://doi.org/10.1145/3767317)。 | MSR `usr_0`、`proj_0`、`hm_0`、`wdev_0`，以及两个 Tencent CBS 替代负载（卷 10029、10039，非论文原始卷） |
| LLGAN | Heyu Zhang 等， “Accurate Generation of I/O Workloads Using Generative Adversarial Networks”，IEEE NAS 2024，DOI [10.1109/NAS63802.2024.10781347](https://doi.org/10.1109/NAS63802.2024.10781347)。 | Financial1、K5Cloud、Systor、WebSearch1 |
| TraceDiff | Tianren Zhou 等， “TraceDiff: Autoregressive Latent Diffusion for High-Fidelity Storage I/O Trace Synthesis”，IEEE NVMSA 2026。 | MSR `hm_0`、`src1_2`、`prxy_0` |
| DiffGen | Jian Liu 等， “DiffGen: Optimizing I/O Trace Generation with Differentiated Modeling Techniques”，ICA3PP 2025，DOI [10.1007/978-981-95-8414-7_25](https://doi.org/10.1007/978-981-95-8414-7_25)。 | Baleen、RocksDB、Systor |

TraceDiff 的固定上游源码和引用信息保存在 [`external/TraceDiff`](external/TraceDiff)。其上游声明使用 MIT 许可证。DiffGen 上游依赖的仓库地址和提交号见 [`diffgen_upstream/evidence/third-party-commits.json`](diffgen_upstream/evidence/third-party-commits.json)。

## 权重下载

四篇论文的最终权重按方法打包，可在 [GitHub Release](https://github.com/ziye515/four-paper-reproduction/releases/tag/weights-v1) 分别下载。数据准备、加载和评分命令见[免训练复跑指南](WEIGHTS.md)。

## 我们跑出的结果

以下均为本地复现测量值。每类结果均附对应汇总和最终结果目录。

| 论文 | 本地结果摘要 |
|---|---|
| LLGAN | 四个负载三轮全长回放的 IOPS 相对误差分别为 Financial1 84.06%、K5Cloud 卷 0 30.38%、Systor LUN0 57.03%、WebSearch1 3.94%。见 [`四篇论文复现说明.md`](四篇论文复现说明.md) 和 [`evidence/llgan-final-campaign`](evidence/llgan-final-campaign)。 |
| PPGAN | 四个 MSR 卷校准后，写占比绝对误差平均 4.78 个百分点，正写计数 CDF KS 平均 0.0430。六个负载各两窗的合成写页命中率平均 29.92%。见[结果记录](evidence/ppgan-mqsim)。 |
| TraceDiff | 三卷统一 220 轮续训在固定验证段的 24 项检查中达到 12 项。读写准确率平均 73.84%，请求大小准确率平均 49.61%。见 TraceDiff 章节和 [`evidence/tracediff-final`](evidence/tracediff-final)。 |
| DiffGen | 尺度适配保真度评测中，212 项有效比较为 122 胜、1 平、89 负。Baleen 缓存评测中，288 项有效比较为 150 胜、138 负。见 [`evidence/DiffGen`](evidence/DiffGen)。 |

[权重与免训练复跑指南](WEIGHTS.md)提供各方法的下载、数据准备、加载和评分步骤。历史测量和结果见 [evidence](evidence)，仓库文件清单见 [PUBLICATION_MANIFEST.json](PUBLICATION_MANIFEST.json)。

## 环境和快速开始

[当前源码 ZIP](https://github.com/ziye515/four-paper-reproduction/archive/refs/heads/main.zip)包含精简后的代码和最终结果。权重按方法单独下载。

已验证环境为 Ubuntu 22.04 WSL2、Python 3.10.21、PyTorch 2.9.1+cu128 和 8 GiB RTX 5060 Laptop GPU。部分步骤支持 CPU，但并非所有运行都验证过 CPU 等价性。

```bash
git clone --depth 1 https://github.com/ziye515/four-paper-reproduction.git
cd four-paper-reproduction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

部分脚本沿用历史相对路径，需在仓库同级准备 `../data/msr/`、`../data/spc/` 和 `../data/systor/`。`src/fetch_*.py` 提供数据下载和来源记录。K5Cloud 需要通过数据提供方的许可与访问流程。来源链接、文件名、校验值和已知选段规则见 [`DATA_SOURCES.md`](DATA_SOURCES.md) 及 `data/*.provenance.json`。

### LLGAN

```bash
python run_matrix.py configs/llgan_stochastic_rank.json "$HOME/runs/llgan-confirmation"
```

此配置运行 Financial1、WebSearch1 和 Systor。K5Cloud 单独配置在 `configs/llgan_k5_official.json`。系统回放另需 Linux `btreplay`、配置好的块设备后端以及相应系统权限，完整命令见 [`REPRODUCTION.md`](REPRODUCTION.md)。

### PPGAN

```bash
python run_matrix.py configs/ppgan_sparse.json "$HOME/runs/ppgan" --keep-going
```

训练网格用 `src/ppgan_calibrate.py` 校准，再由 `src/ppgan_mqsim.py` 使用固定提交和补丁的 MQSim 回放。具体参数见 [`REPRODUCTION.md`](REPRODUCTION.md)。

### TraceDiff

见[权重生成命令](WEIGHTS.md#tracediff)和[训练说明](REPRODUCTION.md#5-tracediff)。

### DiffGen

仓库包含复现封装、保存的 DiffGen 上游源码模块、固定依赖提交记录和评估结果。按 [`REPRODUCTION.md`](REPRODUCTION.md) 的分阶段命令准备公开数据集片段、运行上游方法并重新生成对照表。

## 目录

- `src/` 是数据准备、训练、评分和回放脚本。
- `configs/` 是实验配置和上游补丁。
- `evidence/` 是最终指标、逐窗口回放数据及复算使用的基线轨迹。
- `diffgen_upstream/` 保存 DiffGen 上游源码和运行脚本。
- `diffgen_original_reproduction/` 保存较早的独立复现实现和结果摘要。
- `REPRODUCTION.md` 和 `四篇论文复现说明.md` 说明复现环境与运行过程。

## 许可证与数据

本项目原创代码和说明采用 MIT 许可证。第三方源码遵循各自的许可证。数据集仍受其提供方条款约束，仓库不重新分发原始授权轨迹。
