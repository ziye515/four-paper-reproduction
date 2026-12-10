# 代码入口索引

本文档按照“准备输入、训练或生成、评估、回放、证据”整理当前代码入口。文件保留原有路径，现有相对路径和运行脚本可以继续使用。

## 公共入口

| 文件 | 用途 |
|---|---|
| `run_matrix.py` | 读取 JSON 配置，顺序运行一组实验并保存日志和状态 |
| `snapshot.py` | 保存运行目录、代码和环境快照 |
| `configs/paper_targets.json` | 登记四篇论文的指标名称、方向和本地参考配置 |
| `environment.txt` | 记录已验证的 Python 和系统依赖 |
| `evidence/` | 存放最终测量结果和复算所用的基线轨迹 |

## LLGAN

| 阶段 | 入口 |
|---|---|
| 训练队列 | `run_llgan_parallel.py` |
| 单项或专项确认 | `advance_llgan_reproduction.py`、`confirm_k5_phase_calibration.py` |
| 基线训练 | `run_llgan_baselines.py` |
| 数据准备 | `src/accurate.py`、`src/accurate_calibrate.py` |
| 分布评估 | `src/accurate_evaluate.py`、`src/accurate_mmd_sensitivity.py` |
| 设备回放 | `src/accurate_btreplay.py`、`src/instrument_btreplay.py` |
| 缓存评估 | `src/accurate_cache.py` |
| 泛化与漂移 | `src/accurate_drift.py` |

主要配置为 `configs/llgan.json`、`configs/llgan_stochastic_rank.json`、`configs/llgan_feedback.json`、`configs/llgan_k5_official.json` 和 `configs/llgan_systor_single.json`。

## PPGAN

| 阶段 | 入口 |
|---|---|
| 批量训练 | `run_matrix.py` + `configs/ppgan_sparse.json` |
| 单项训练 | `src/ppgan.py` |
| 生成结果评估 | `src/ppgan_evaluate.py` |
| 分位数校准 | `src/ppgan_calibrate.py` |
| 热图与表格 | `src/ppgan_heat.py`、`src/ppgan_table1.py` |
| MQSim 回放 | `src/ppgan_mqsim.py` |
| 回放控制变量 | `src/ppgan_decode_controls.py`、`src/ppgan_size_control.py` |
| 短间隔局部性 | `src/ppgan_short_reuse.py`、`src/ppgan_page_reuse.py` |
| MQSim 插桩 | `src/instrument_mqsim.py` |
| 归因分析 | `ppgan_attribution.py`、`run_ppgan_attribution.py` |

主要配置为 `configs/ppgan_sparse.json`、`configs/ppgan_wdev2.json` 和 `configs/mqsim-*.patch`。

## TraceDiff

| 阶段 | 入口 |
|---|---|
| 数据准备 | `src/prepare_tracediff.py` |
| 作者实现训练和生成 | `run_tracediff.py` |
| 逐阶段续训 | `run_tracediff_progressive.py` |
| 延长预算和再训练 | `run_tracediff_retraining.py` |
| 指标重算 | `src/tracediff_evaluate.py`、`src/tracediff_metrics.py` |
| 顺序地址解码 | `src/tracediff_sequential_address.py` |
| PALSYN 式基线 | `src/tracediff_palsyn.py` |
| 训练历史和大小诊断 | `src/tracediff_history_size.py`、`src/tracediff_diagnostics.py` |

主要配置为 `configs/tracediff_author.json`、`configs/tracediff_author_longer.json`、`configs/tracediff_bounded.json` 和三个 `tracediff-*.patch` 文件。

## DiffGen

| 阶段 | 入口 |
|---|---|
| Systor 原单位预热 | `src/diffgen_systor_warmup.py` |
| 生成描述符和轨迹 | `src/diffgen_systor_generate.py` |
| 指标对照 | `src/diffgen_systor_compare.py` |
| 论文表格审计 | `src/diffgen_comparison_audit.py` |

DiffGen 的生成和回放实现位于 [diffgen_upstream](diffgen_upstream)。

## 运行结果的位置

最终结果路径见[复现说明](四篇论文复现说明.md#8-结果与复核)。复跑脚本将新生成的轨迹、指标和日志写到命令行指定的运行目录。
