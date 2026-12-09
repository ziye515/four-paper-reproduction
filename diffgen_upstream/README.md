# DiffGen 论文复现

目标论文：**DiffGen: Optimizing I/O Trace Generation with Differentiated Modeling Techniques**（ICA3PP 2025，LNCS 16385，2026，447–466）。原论文保留在 `PDF合并.pdf`。

这是独立实现。已知设置、补充设置与复现缺口详见 `docs/protocol.md`，不能将补充设置下的结果当作作者原始代码的结果。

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
- `results/physical`：36 个完整 10k 轨迹配置的文件回放、审计及待授权的完整容量网格。
- `results/figures`：8 组 SVG/PDF/PNG、逐图源 CSV 和哈希清单；预览已逐图检查。
- `results/release`：带逐文件 SHA-256 的源码/结果包，具体数组覆盖以包内清单为准。
- `evidence`：原文提取、安装版本、GPU 验证、来源与校验信息。

最新结果及剩余缺口见 `RESULTS.md`。磁盘回放实现与限制见 `docs/physical-replay.md`。
会话中断后的连接、完成项和待授权预算见 `docs/continuation.md`。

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

`publication` 不启动新训练或新回放。全部可用方法/六策略/五容量的完整缓存网格
为 600 个配置，已有 36 个、待运行 564 个；新增实测和逻辑参考共 11,280,000 次请求，
预计测量 28–160 分钟，整轮硬上限 4 小时，工作文件峰值约 41.3 MiB。
根据用户 AGENTS.md，该预算需要新的明确批准，当前运行器会拒绝无授权启动。
预算详情和后续操作见 `docs/continuation.md`。

结果对照见 `docs/claim-assessment.md`，图表检查见 `docs/figure-qa.md`。
RocksDB/SYSTOR 的原版 TRAGEN/JEDI 仍因固定 10 GB 预热缺少 12 个字段，
完整的物理 SSD/HDD 协议也尚未验证。完成更多缓存配置不会自动消除这些限制。

**完整复现状态：进行中。** 以实际输出和 `docs/protocol.md` 的完成清单为准，不能因代码存在或环境安装完成就认定论文已经复现。
