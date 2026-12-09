# DiffGen 复现结果（持续更新）

本报告仅根据已落盘的真实输入、模型和实验输出生成。**完整复现仍在进行中**。
论文子轨迹、ID 定义及部分指标口径不明确，以下数值对照是公开信息下的独立复现，不能宣称与作者完全同协议。详见 `docs/protocol.md`。

## 实际输入

| 数据 | 记录数 | 处理后 SHA-256 前缀 | 来源片段 |
| --- | --- | --- | --- |
| baleen | 10000 | 31b4666190a08a12... | 201910/Region1/full_0_0.1.trace, original file order |
| rocksdb | 10000 | 6116bcd44f693c31... | official ssdtrace-sample, first 10000 records (no event filtering) |
| systor | 10000 | 7275c011f92d8d9a... | 2016022207-LUN0.csv.gz |

## 环境验证

- NVIDIA GeForce RTX 5060 Laptop GPU，7.96 GiB 显存，架构 sm_120。
- PyTorch 2.9.1+cu128 / CUDA 12.8 / cuDNN 91002。
- GPU 矩阵运算及反向传播通过，有限梯度：True。

## 字段分类器

从 32 种概率分布独立采样得到 6,400 个合成数组；训练 4480，测试 1920；噪声仅加在测试集，幅度定义见配置。

| 模型 | 干净测试 | 均匀噪声 | 指数噪声 |
| --- | --- | --- | --- |
| RF | 79.38% | 66.35% | 66.72% |
| DT | 69.11% | 49.95% | 48.96% |
| SVM | 64.01% | 58.65% | 57.50% |
| KNN | 52.19% | 44.84% | 44.38% |
| NB | 61.61% | 50.73% | 51.82% |

## 实际 DiffGen 路由

| 数据 | 字段 | 路由 | RF 预测分布 | 置信度 | 唯一值比例 |
| --- | --- | --- | --- | --- | --- |
| baleen | ID | continuous | powerlaw | 43.00% | 20.79% |
| baleen | Size | categorical | powerlaw | 38.00% | 0.84% |
| baleen | Timestamp | continuous | powerlaw | 52.33% | 99.96% |
| rocksdb | ID | continuous | powerlaw | 67.00% | 16.96% |
| rocksdb | Size | categorical | beta | 27.67% | 0.33% |
| rocksdb | Timestamp | continuous | powerlaw | 24.33% | 100.00% |
| systor | ID | continuous | weibull_max | 32.00% | 96.04% |
| systor | Size | continuous | beta | 21.00% | 2.19% |
| systor | Timestamp | continuous | powerlaw | 54.00% | 99.72% |

该路由未被强制调整为论文叙述的“Baleen ID→Histogram、Size→Lévy”。样本选择和未公开的分类器训练细节会影响结果。

## 主实验完成情况

神经网络/DiffGen 主实验已完成 36/36 个字段任务；含可用原版基线共 51/63 个字段。统计与分类字段不需要神经网络 epoch。

| 数据 | 方法 | 字段完成数 | 已训练神经字段的 epoch 数 | 状态 |
| --- | --- | --- | --- | --- |
| baleen | DiffGen | 3/3 | 6、6 | 有 10k 输出 |
| baleen | Transformer | 3/3 | 6、6、6 | 有 10k 输出 |
| baleen | LSTM | 3/3 | 6、6、6 | 有 10k 输出 |
| baleen | RNN | 3/3 | 6、6、6 | 有 10k 输出 |
| baleen | TraceRAR | 3/3 | - | 有 10k 输出 |
| baleen | TRAGEN | 3/3 | - | 有 10k 输出 |
| baleen | JEDI | 3/3 | - | 有 10k 输出 |
| rocksdb | DiffGen | 3/3 | 6、6 | 有 10k 输出 |
| rocksdb | Transformer | 3/3 | 6、6、6 | 有 10k 输出 |
| rocksdb | LSTM | 3/3 | 6、6、6 | 有 10k 输出 |
| rocksdb | RNN | 3/3 | 6、6、6 | 有 10k 输出 |
| rocksdb | TraceRAR | 3/3 | - | 有 10k 输出 |
| rocksdb | TRAGEN | 0/3 | - | 未完成 |
| rocksdb | JEDI | 0/3 | - | 未完成 |
| systor | DiffGen | 3/3 | 6、6、6 | 有 10k 输出 |
| systor | Transformer | 3/3 | 6、6、6 | 有 10k 输出 |
| systor | LSTM | 3/3 | 6、6、6 | 有 10k 输出 |
| systor | RNN | 3/3 | 6、6、6 | 有 10k 输出 |
| systor | TraceRAR | 3/3 | - | 有 10k 输出 |
| systor | TRAGEN | 0/3 | - | 未完成 |
| systor | JEDI | 0/3 | - | 未完成 |

## 论文明确给出的数值对照

论文值取自 p.457 正文，未从柱状图猜数。MSE 使用原始输入的 Z-score；MMD 使用线性无偏 RBF 估计。论文未给出对应口径，因此差值只表示数值差异。

| 数据 | 字段 | 方法 | 指标 | 论文 | 本次 | 数值变化 |
| --- | --- | --- | --- | --- | --- | --- |
| baleen | Timestamp | DiffGen | MMD | 0.375 | 0.853101 | +127.5% |
| baleen | Timestamp | TraceRAR | MMD | 0.626 | 0.169230 | -73.0% |
| baleen | Timestamp | JEDI | MMD | 1.057 | 0.282196 | -73.3% |
| baleen | Timestamp | TRAGEN | MMD | 0.617 | 0.631531 | +2.4% |
| baleen | Timestamp | Transformer | MMD | 0.721 | 0.840777 | +16.6% |
| baleen | Timestamp | LSTM | MMD | 0.587 | 0.791913 | +34.9% |
| baleen | Timestamp | RNN | MMD | 0.592 | 0.379739 | -35.9% |
| rocksdb | Timestamp | DiffGen | MSE | 0.369 | 1.087108 | +194.6% |
| rocksdb | Timestamp | TraceRAR | MSE | 0.719 | 10.412026 | +1348.1% |
| rocksdb | Timestamp | Transformer | MSE | 0.381 | 1.231858 | +223.3% |
| rocksdb | Timestamp | LSTM | MSE | 0.579 | 0.948605 | +63.8% |
| rocksdb | Timestamp | RNN | MSE | 0.56 | 3.351946 | +498.6% |
| systor | Size | DiffGen | MSE | 0.82 | 1.482663 | +80.8% |
| systor | Size | TraceRAR | MSE | 1.295 | 1.932755 | +49.2% |
| systor | Size | Transformer | MSE | 1.44 | 1.266833 | -12.0% |
| systor | Size | LSTM | MSE | 1.168 | 1.649430 | +41.2% |
| systor | Size | RNN | MSE | 0.968 | 1.011586 | +4.5% |

原始输入、神经模型的后处理前后数组、原版生成器原始输出及每字段指标均保留。MMD² 的采样置信区间保存在结果 JSON 中；截断后的 MMD=0 不等于两分布相同。

## 原版统计基线

| 数据 | 基线 | 阶段 | 退出码 | 生成记录数 |
| --- | --- | --- | --- | --- |
| baleen | JEDI | generation | 见作业退出码 | 10000 |
| baleen | JEDI | original_modeler | 0 | 0 |
| baleen | TRAGEN | generation | 见作业退出码 | 10000 |
| baleen | TRAGEN | original_modeler | 0 | 0 |
| baleen | TraceRAR | analyze+generate | 0 | 10000 |
| baleen | TraceRAR | analyze+generate | 1 | - |
| rocksdb | JEDI | original_modeler | 1 | 0 |
| rocksdb | TRAGEN | original_modeler | 1 | 0 |
| rocksdb | TraceRAR | analyze+generate | 0 | 10000 |
| rocksdb | TraceRAR | analyze+generate | 1 | - |
| systor | JEDI | original_modeler | 1 | 0 |
| systor | TRAGEN | original_modeler | 1 | 0 |
| systor | TraceRAR | analyze+generate | 0 | 10000 |
| systor | TraceRAR | analyze+generate | 1 | - |

表中保留失败尝试和后续成功尝试；完成数以主实验实际 10k 输出为准。TraceRAR 采用原版生成器，启动兼容补丁仅跳过分析模式无须执行的超线程/IRQ 配置。它先复制输入前缀，因此评估只取后续新采样的 10k 条，原始全输出保留。
Baleen TRAGEN 的 7,000 万对象预采样已在用户批准的 6 GiB/30 分钟预算内完成；原版生成耗时见 generation-result.json。RocksDB/Systor 的 10k 输入不足以越过 TRAGEN/JEDI 固定 10 GB 预热，原版建模器失败。Baleen JEDI 最初因 int(req_rate) 模零被预检拦住；后来通过原版请求率参数设置为 1，再按记录的比例换回秒，完成了独立获批的 2,000 万对象/1,000 万步混合运行。概率模型及生成器源码未改，外部预算计数器禁止追加对象池。
Systor TraceRAR 虽生成 10k 条，但时间戳误差极大；输入保留了非单调时间戳，原版无符号时间差处理与之不兼容。该输出保留为异常结果，不当作正常时序基线。

| 数据 | 首次出现对象总量（GB） | 达到 10 GB 的记录位置 | 预热后剩余记录 | 时间戳倒退次数 |
| --- | --- | --- | --- | --- |
| baleen | 12.860932 | 7930 | 2070 | 0 |
| rocksdb | 0.197895 | 无法达到 | - | 0 |
| systor | 0.381489 | 无法达到 | - | 2680 |

此处采用原版适配器的十进制 KB 单位，并在对象首次出现时累计大小。Baleen 的原版描述符只统计预热后的 2,070 条记录；RocksDB/SYSTOR 的整个 10k 前缀也不足以完成固定预热。增加算力或重跑不能解决这个输入条件。核对脚本、上游源码行号和哈希保存在 results/baseline-readiness.json。

## CacheSim 原始策略的逻辑命中率

| 数据 | 方法 | 平均绝对差（百分点） | 策略×容量点 |
| --- | --- | --- | --- |
| baleen | TRAGEN | 17.7217 | 30 |
| baleen | JEDI | 8.1797 | 30 |
| baleen | LSTM | 35.6010 | 30 |
| baleen | TraceRAR | 34.2267 | 30 |
| baleen | DiffGen | 33.1003 | 30 |
| baleen | RNN | 34.9440 | 30 |
| baleen | Transformer | 32.6490 | 30 |
| rocksdb | LSTM | 19.6447 | 30 |
| rocksdb | TraceRAR | 21.2787 | 30 |
| rocksdb | DiffGen | 77.6210 | 30 |
| rocksdb | RNN | 63.1177 | 30 |
| rocksdb | Transformer | 39.5403 | 30 |
| systor | LSTM | 95.6520 | 30 |
| systor | TraceRAR | 97.3040 | 30 |
| systor | DiffGen | 74.8643 | 30 |
| systor | RNN | 95.1373 | 30 |
| systor | Transformer | 76.2440 | 30 |

每条记录作为一个对象请求，容量按参考对象集合比例固定。此部分只复用 CacheSim 策略核心，不包含物理 SSD/HDD I/O。缺少物理延迟结果时，不填充 Table 3 的 Average Latency。

## 磁盘 I/O 验证

| 磁盘 | 型号 | 系统报告的介质 | 接口 | 容量 |
| --- | --- | --- | --- | --- |
| 1 | Lenovo USB Hard Drive | Unspecified | USB | 2.00 TB |
| 0 | SAMSUNG MZVL81T0HFLB-00BH1 | SSD | NVMe | 1.02 TB |

C、D 属于三星 SSD；E、F 属于 USB 外置盘。外置盘是否为旋转机械介质尚未确认。原来的 WSL /mnt/f 失效，已在项目 scratch/host-usb 路径重新挂载既有 F: 卷；没有改动分区或持久挂载配置。

两个小文件直接 I/O 预检：通过。O_DIRECT 只证明此调用路径可用，不能单独证明所有访问绕过了宿主机缓存。

六策略文件回放预检：通过，已测请求 768。该预检只使用固定小样例，完整 10k 对象轨迹的后续实测见下节。

## 完整 10k 轨迹的文件回放

| 数据 | 方法 | 策略数 | 实际请求数 | 平均请求时长（ms） |
| --- | --- | --- | --- | --- |
| baleen | DiffGen | 6 | 60000 | 0.385380 |
| baleen | Real | 6 | 60000 | 0.590848 |
| rocksdb | DiffGen | 6 | 60000 | 0.857690 |
| rocksdb | Real | 6 | 60000 | 0.491386 |
| systor | DiffGen | 6 | 60000 | 0.390169 |
| systor | Real | 6 | 60000 | 1.133266 |

原始逐请求时长与逻辑命中数核对：36/36 个配置，360000 次实测请求。每个配置使用全部 10k 记录。
协议为 6% 对象容量、只读 4 KiB 对象、按 ID 排序压缩地址；未回放原 Size、读写类型和原始地址间隔。WSL 宿主机缓存及 USB 介质类型仍有限制，不能将这张表称为论文 Table 3 的 SSD/HDD 等价复现。

## 参数与敏感性实验

- Table 2：已保存 26/26 个配置结果，45/45 个训练损失点。使用完整 Baleen 10k Timestamp；论文未指定具体字段和全部中间网格值。1–15 epoch 的点来自同一条 15 epoch 训练轨迹的实际 epoch 端点。
- Fig.8：四个神经/DiffGen 方法已保存 60/60 个字段结果；三个原版统计基线已保存 45/45 个字段结果。异长比较使用明确命名的全分位数 MSE 和子采样 MMD，不能当作未定义的论文 MSE 的同口径值。前缀复用没有独立计时；TraceRAR 的合并分析/生成耗时也不冒充纯生成耗时。
- Figs.9–10：已保存 57/57 个字段结果。固定输入、随机种子、权重且路由相同时复用同一实际输出和测量时间，未伪造独立计时重复。
- 实物审计：171 项数组/合并 CSV/检查点/路由哈希核对，状态 通过。审计不代表缺失方法或物理时延已完成。

| 原版基线 | 已有长度 | 长度覆盖 |
| --- | --- | --- |
| TraceRAR | 5000、10000、15000、20000、25000 | 5/5 |
| TRAGEN | 5000、10000、15000、20000、25000 | 5/5 |
| JEDI | 5000、10000、15000、20000、25000 | 5/5 |

| 新增原版运行 | 输出记录 | 生成阶段秒数 | 受限对象采样数 |
| --- | --- | --- | --- |
| TRAGEN | 25000 | 55.453 | 70000000 |
| JEDI | 25000 | 165.508 | 20000000 |

两次 25k 运行经用户于 2026-10-29 明确继续后执行，原有 10k 结果未被覆盖。15k/20k 为新 25k 输出的前缀，其保真度可计算，但没有独立生成耗时。

| 参数 | 本次最低训练损失的取值 | 训练 MSE | 论文选择 |
| --- | --- | --- | --- |
| layers | 1 | 0.000382901 | 3 |
| epochs | 15 | 0.000486402 | 6 |
| d_model | 64 | 0.000806451 | 256 |
| heads | 2 | 0.00162586 | 4 |
| feedforward | 64 | 0.00167155 | 256 |
| window | 250 | 0.00156624 | 200 |
| step | 20 | 0.0014746 | 10 |

以上是在明确训练配置下观察到的训练损失，不是测试集泛化结论，也没有据此改动主实验默认配置。

## 完整缓存网格计划

全部可用方法 × 六策略 × 五容量：600 个配置，已有 600 个配置，待运行 0 个。
新增磁盘请求 0 次，加逻辑参考共 0 次请求。
本任务的大规模实验已获得用户明确授权，原文与运行边界保存在 evidence/task-resource-authorization.json 和 evidence/full-cache-resource-authorization.json。默认对象网格以 results/physical/full-audit.json 的逐请求核对结果为准。

## 尺度适配的完整比较矩阵

该补充口径已核对 63/63 个字段及 6/6 次 TRAGEN/JEDI 原版生成，模型和生成器源码未改；输入坐标的有效预热、分箱与容量尺度发生变化，见 docs/scale-adapted-protocol.md。该口径独立保存，默认失败记录仍保留。
全部 216 项基线指标对照中有 125 项更好；去除 SYSTOR TraceRAR Timestamp 的 4 项输入兼容异常后，212 项中有 122 项更好，比例 57.55%。该分母不能视为论文的 252 项分母。
字段指标、计时与逐项比较分别见 results/scale-adapted/fidelity.csv、timing.csv、pairwise-comparisons.csv；原始输出与指标重算审计见 output-audit.json。
补充口径对象网格已经核对 720/720 个配置，其余公共方法按真实源文件和二进制哈希复用，不冒充重复计时。

Windows 原生文件句柄无缓冲模式验证：通过。这项验证使用独立临时文件；不把早先 WSL 对象回放追认为原生无缓冲测试。外置盘的旋转介质类型仍未确认。

## 保留 Size 的原生块缓存回放

6% 参考块容量下，计划 144 个配置，已完成独立逐请求审计 8 个。真实大小按 4 KiB 块覆盖向上取整，零大小元数据行不执行载荷 I/O；按 ID 的独立区间压缩地址，保持行序，使用只读请求，不按时间戳等待。
CacheSim 原版策略与 readItem 产生块操作计划；Windows 原生无缓冲句柄执行连续块请求，不跨输入行合并。记录的时延包含范围解码和签名检查，不包含离线策略录制时间。这部分不等于作者未公开的精确地址、读写和硬件协议。

## 补齐实际计时与 CPU/GPU 对照

35 个方法/长度组合中，有 24 个保存了可分离的生成耗时；TraceRAR 独立阶段计时已核对 0/7 次。分析、生成和进程总时长分列；阶段内的原版输入复制和文件输出仍计入生成耗时。
耗时与同次真实输出的保真度配对已核对 0/105 个字段。新生成的统计基线和 TraceRAR 计时输出保存在独立目录，不把它们的时间赋给原先用于缓存或保真度的另一条轨迹。
CPU/CUDA 同配置对照已核对 0/9 个字段。CPU 使用四线程，连续字段保持六轮、200 点窗口、步长 10 和原批量设置；GPU 复用已经完成的真实计时。CPU 输出单独保存，未覆盖 CUDA 主结果。本机 i9/RTX 5060 与论文硬件不同，论文的训练/生成降幅仅作参考。

依赖队列最后记录状态：`waiting_for_native`；已开始 0 个后续阶段。状态文件只是快照，是否仍在运行须核对其中 PID 的实际命令。队列只在完整原生核心网格通过审计且进程终结后启动计时作业。

## 复现图表与结论核对

已生成 8 组 SVG/PDF/PNG 图表及逐图源数据，入口为 results/figures/README.md。
Mac 预览已逐图检查标题、坐标、图例与缺失格，记录见 docs/figure-qa.md。
逐项结论对照见 docs/claim-assessment.md；Table 3 形状的原始单位与标准化误差分别保存于 results/cache/utility-hr.csv 和 results/physical/utility-latency.csv。缺失方法、未测时延和复用时间不以插值填补。

现有 168 项基线字段/指标对照中，DiffGen 有 90 项更好、1 项近似相等，更好比例 53.57%。该分母和输入/指标协议与论文不同，本次没有验证论文报告的优势比例。

## 交付与同步

Mac 已接收并校验 51 个默认主实验数组、18 个尺度适配数组和 105 个长度数组。生成输出归档为 results/release/DiffGen-generated-outputs.tgz；完整 SHA-256 与范围见 evidence/outputs-sync.json。
Mac 上还对尺度适配的 63 个字段独立重算了指标并核对原始生成输出。源码/结果 ZIP 由当前实物构建并逐文件校验，清单明确包含哪些数组。大模型检查点与全量物理逐请求日志仍保存在 VM。
早期未完成下载的旧源码 ZIP 是历史快照，不作为当前结果覆盖范围。

## 尚需完成

- 默认口径仍缺 12 个原版基线字段；尺度适配口径已有 63/63 个字段，两个口径分开报告。
- 完成并审计保留 Size 的原生 I/O 回放，按实际硬件与服务时间定义报告时延。
- 七种方法的全部 105 个长度字段输出已齐全；仍须补齐独立计时并配对同次输出。
- CPU/CUDA 对照 0/9 个字段；TraceRAR 分阶段计时 0/7 次，以各自独立审计为准。
- 原文公开结论已逐项对照；仍需补足未公开设置和硬件协议证据。

完整目标未通过审计前，不把环境成功、通过测试、某个单字段完成或局部指标接近论文当作完整复现成功。
