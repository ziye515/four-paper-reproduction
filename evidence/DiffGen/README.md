# DiffGen 论文复现

目标论文：**DiffGen: Optimizing I/O Trace Generation with Differentiated Modeling Techniques**（ICA3PP 2025，LNCS 16385，2026，447–466）。原论文保留在 `PDF合并.pdf`。

这是独立实现。已知设置、补充设置与复现缺口详见 `docs/protocol.md`，不能将补充设置下的结果当作作者原始代码的结果。

输入对齐已单独复核，见 `docs/data-alignment-audit.md`：三个数据来源对应原文引用，
30,000 条冻结输入与既定映射核对通过；作者确切子轨迹及事件预处理尚未确认。
尤其 RocksDB 当前保留所有块层事件，并将 1,528 条无地址事件补为 ID=0、Size=0。
这些转换不能视为作者已公开的处理方式，扩大实验前应优先明确输入协议。

## 运行位置

- 本机：当前 `DiffGen 复现` 文件夹，保存源代码、论文、原始前缀与已同步结果副本。大体积 `.pt` 检查点主要保存在虚拟机；本地文件存在不代表已同步全部远程产物。
- GPU 虚拟机：`ssh ziye-ubuntu`，项目位于 `/home/ziye/diffgen-reproduction`。
- 独立 Python 环境：`/home/ziye/diffgen-reproduction/env`，PyTorch 2.9.1 + CUDA 12.8。
- GPU：RTX 5060 Laptop GPU，约 8GB 显存。实际运算证明写入 `evidence/gpu.json` 后才算验证通过。

## 可重跑入口

```bash
ssh ziye-ubuntu
cd ~/diffgen-reproduction
# 已安装的环境直接使用；全新环境才执行 scripts/bootstrap.sh。
python3 scripts/launch.py data --datasets baleen rocksdb
env/bin/python scripts/prepare_data.py systor --source data/raw/systor-first10000.csv
python3 scripts/launch.py main --datasets baleen rocksdb systor
```

启动命令立即返回监督进程 PID。`logs/main-status.json` 是任务记录；用 `ps -p <PID> -o pid,ppid,pgid,etime,args` 查看实际进程。日志在 `logs/<任务>.log`。同一 phase 已运行时启动器会拒绝重复启动。

单字段复跑（会续用 epoch 检查点）：

```bash
PYTHONPATH=src python3 scripts/bounded.py -- env/bin/python -m diffgen.experiment field \
  --dataset baleen --method DiffGen --field Timestamp
PYTHONPATH=src env/bin/python -m diffgen.experiment collect
```

主配置在 `configs/paper.json`；没有为了跑通而减小论文的 10k 规模或 6 epoch。

已有结果的汇总、审计和敏感性实验入口：

```bash
PYTHONPATH=src env/bin/python -m diffgen.experiment collect
env/bin/python scripts/bounded.py --seconds 120 -- env/bin/python scripts/audit_main.py
python3 scripts/launch.py sweeps
```

`scripts/launch.py <phase> --tasks <任务名...>` 可以只运行指定任务，避免重复训练或重复基准。原版 TRAGEN/JEDI 的大对象池不在默认队列中；本次已经授权并完成的单次运行有独立监督日志和资源授权记录，启动器会拒绝重复启动。

## 目录

- `src/diffgen`：RF/特征、统计与 Markov 生成器、PyTorch 神经模型、评估。
- `scripts`：真实数据准备、GPU/实现验证、任务监督、CacheSim 接口。
- `data/raw`、`data/processed`：真实前缀、统一三字段 CSV、来源与 SHA-256。
- `third_party`：数据与基线的官方仓库副本；对应提交保存在 `evidence/third-party-commits.json`。
- `results/classifier`：分类器、数据划分、clean/noisy 分类评估。
- `results/main/<数据>/<方法>/<字段>`：模型检查点、逐 epoch loss、原始与后处理生成数据、单字段指标。
- `results/fidelity.csv`、`results/timing.csv`：已完成字段的实际结果。
- `results/cache`：原始 CacheSim 策略的逻辑缓存命中率。物理 SSD/HDD 平均延迟需另行验证，不能用 CPU 执行耗时冒充。
- `results/sweeps`：参数检查点、长度生成序列与阈值路由记录；总表为 `parameter-study.csv`、`length-sensitivity.csv`、`routing-sensitivity.csv`。
- `results/output-audit.json`：生成数组、合并 CSV、原版生成结果、检查点、路由哈希与缓存配置的实物核对。
- `results/physical`：600 个默认口径缓存配置的完整 10k 文件回放、独立审计及按 Size 回放的补充协议。
- `results/figures`：8 组 SVG/PDF/PNG、逐图源 CSV 和哈希清单；预览已逐图检查。
- `results/release`：带逐文件 SHA-256 的源码/结果包，具体数组覆盖以包内清单为准。
- `evidence`：原文提取、安装版本、GPU 验证、来源与校验信息。

最新结果及剩余缺口见 `RESULTS.md`。磁盘回放实现与限制见 `docs/physical-replay.md`。

短前缀基线的补充坐标实验在 `docs/scale-adapted-protocol.md` 中预先登记，结果单独存于 `results/scale-adapted`。这组实验改变原版默认参数对应的物理尺度，不覆盖已有结果，也不等同于作者同协议证据。
会话中断后的连接、完成项和已授权的资源边界见 `docs/continuation.md`。

后续补充实验：

```bash
python3 scripts/launch.py original-length
env/bin/python scripts/bounded.py -- env/bin/python scripts/baseline_readiness.py
env/bin/python scripts/physical_replay.py plan
python3 scripts/launch.py physical
python3 scripts/launch.py finalize
```

长度实验已经补齐 35 个方法/长度组合、105 个字段。新增 TRAGEN/JEDI 25k 运行
均成功退出，授权记录见 `evidence/length-resource-authorization.json`；
15k/20k 为新增输出前缀，没有独立计时。上述原版作业已完成，不需要再次启动。
`physical` 已完成三组完整 10k 输入下 Real/DiffGen 的六策略、单容量实测。

只重新汇总已有产物并制图、归档：

```bash
python3 scripts/launch.py publication
env/bin/python scripts/bounded.py --seconds 120 -- env/bin/python scripts/package_reproduction.py create
```

`publication` 汇总已有产物。默认口径的 600 个缓存配置已经全部完成并通过逐请求审计，
共实测 600 万次请求。用户对完整复现的任务级资源授权保存在
`evidence/task-resource-authorization.json`，不再需要为同一任务重复询问案例上限。

原版 TRAGEN/JEDI 的默认输入在 RocksDB/SYSTOR 上仍因 10 GB 固定预热失败。
事先登记的尺度适配协议已在 VM 上完成全部六次原版运行，概率模型和生成器源码未改；
但有效物理预热与分箱尺度发生变化，结果单独保存在 `results/scale-adapted`。
该口径的 63 个字段通过原始输出与指标重算审计，见 `docs/scale-adapted-protocol.md`。
完整矩阵仍包含 SYSTOR TraceRAR Timestamp 的诊断异常；有效输入的汇总不将它视为正常竞争结果。

```bash
env/bin/python scripts/bounded.py --seconds 120 -- env/bin/python scripts/audit_profile.py
env/bin/python scripts/full_cache_campaign.py plan --profile scale-adapted
```

Windows 原生无缓冲句柄的功能验证已通过，见 `evidence/native-storage-probe.json`。
外置盘没有提供可确认的旋转介质属性，不能称为已确认 HDD。
现有对象网格每行固定读 4 KiB；`size_replay.py` 的补充实验保留 Size 的块覆盖范围，
使用原版 CacheSim 策略和 Windows 实际 I/O，固定小样例通过后才允许主实验启动。
地址映射、只读请求、时延口径和资源上限均写入其计划，不宣称已经恢复作者未公开的硬件协议。

结果对照见 `docs/claim-assessment.md`，图表检查见 `docs/figure-qa.md`。

原生真实 Size 回放正在串行执行。后续一次性依赖队列已经准备并启动等待，
用于补齐六次原版长度计时、七次 TraceRAR 分阶段计时与九字段 CPU/CUDA 同配置对照。
资源计算、隔离目录及完成证据见 `docs/measurement-completion.md`。
`logs/post-native-status.json` 的 waiting 状态只表示队列等待，不能视为后续实验已经完成。
后续长度表将保真度与同次真实计时输出配对，既有前缀仍保留。

## 当前交付

Mac 上的 `results/release/DiffGen-reports-source.zip` 是源码与报告包，
包含冻结的处理后输入、结果表、8 组图及源数据，**不包含生成数组或模型检查点**。
它有独立的逐文件哈希清单，可用下述命令重建：

```bash
python3 scripts/bounded.py --seconds 120 -- python3 scripts/package_reports.py
```

生成输出已完成一次从 VM 到 Mac 的完整同步，归档为
`results/release/DiffGen-generated-outputs.tgz`，SHA-256 和范围见 `evidence/outputs-sync.json`。
其中包含 51 个默认主实验数组、18 个尺度适配数组、105 个长度数组及部分原版原始输出。
Mac 上已独立重算 63 字段矩阵，通过原始输出与指标核对。
大模型检查点和全量逐请求物理日志仍保存在虚拟机，不将这个轻量归档称作完整 VM 镜像。

尺度适配的结果入口为 `results/scale-adapted/README.md`，另有四组经目视检查的
SVG/PDF/PNG 图。可在 Mac 使用 `build/figure-env/bin/python scripts/make_profile_figures.py` 重建。
源码/结果 ZIP 由 `scripts/package_reproduction.py create` 按当前本地实物生成，
每个文件有哈希，清单会明确默认失败和模型检查点的缺口。

**完整复现状态：进行中。** 以实际输出和 `docs/protocol.md` 的完成清单为准，不能因代码存在或环境安装完成就认定论文已经复现。
