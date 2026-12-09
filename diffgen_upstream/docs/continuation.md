# DiffGen 复现续接记录

更新日期：2026-10-29。原执行会话为“检查 Ubuntu 上的 Tailscale”
（`01a18693-1d6d-7990-8d24-8e5e2c60fc37`）。本记录供认证错误或会话中断后的续接使用，
完成状态仍以当前文件、实际进程和审计为准。

## 连接与环境

- 在 Mac 执行 `ssh ziye-ubuntu`，已有别名自动选择用户、2222 端口和专用密钥。
- 远端项目 `/home/ziye/diffgen-reproduction`；Python 为 `env/bin/python`。
- GPU 为 RTX 5060 Laptop GPU，PyTorch 2.9.1/CUDA 12.8，GPU 前向和反向已验证。
- 不根据 SSH 观察超时重启训练。用状态文件定位 PID 后，核对 `/proc/<PID>/cmdline` 或 `ps`。

## 已完成且核对的工作

- 三组冻结的真实 10k 输入、来源映射、SHA-256。
- 分类器与全部 36 个 DiffGen/Transformer/LSTM/RNN 字段；神经字段均完成六个 epoch。
- 原版 TraceRAR 三组输出、Baleen 原版 TRAGEN/JEDI 输出，总计 51/63 个主实验字段。
- 26 个参数配置、45 个损失点、57 个路由字段、600 个逻辑缓存配置。
- 神经/DiffGen 长度结果 60/60 个字段；原版长度结果 45/45 个字段，总计 105/105。
  七种方法的五个长度齐全；TRAGEN/JEDI 的 15k/20k 为新增 25k 输出前缀，
  前缀复用不具有独立计时。
- 171 项模型、数组、CSV、检查点和原版长度产物审计通过。
- Real/DiffGen × 三数据集 × 六缓存策略的 36 个完整 10k 只读对象回放通过，
  共 360,000 次实际测量；逐请求内容签名和逻辑命中数核对通过。
  全部回放工作进程已退出。具体协议见 `physical-replay.md`。
- `publication` 队列的七项收集、审计、制表、作图和汇总任务全部成功退出。
  8 组 SVG/PDF/PNG 与源 CSV 已生成，Mac 上的预览均已逐图检查。
- 现有 168 项基线字段/指标对照中，DiffGen 有 90 项更好、1 项近似相等。
  该输入/指标协议没有验证论文报告的优势比例，不能将其改写为成功复现。

## 保持明确的限制

- 整体仍未完整复现，不将局部通过改写为整篇成功。
- RocksDB/SYSTOR 的原版 TRAGEN/JEDI 还缺 12 个字段。固定预热要求 10 GB 唯一对象；
  两个前缀分别仅约 0.198 GB 和 0.381 GB。单纯追加算力或重复运行不能解决。
- Baleen 的原版建模器前 7,930 条用于预热，实际描述符只使用后 2,070 条。
- SYSTOR 有 2,680 次时间戳倒退；保留的 TraceRAR 时间字段异常，不算正常时序基线。
- 磁盘实测仅覆盖两个方法、一个容量，使用只读 4 KiB 对象和压缩地址。
  原始 Size、读写类型、地址间隔、全部方法/容量、精确 HDD 介质及宿主机缓存隔离仍有限制。
- 缺少作者子轨迹、分类器细节和部分指标定义，不能调整协议追逐论文数值。

## 已完成的额外 25k 原版运行

`configs/remaining-runs.json` 已准备两个相互隔离的 25k 原版运行：
TRAGEN 7,000 万对象/6 GiB/30 分钟；JEDI 2,000 万对象加原版 1,000 万混合步/6 GiB/60 分钟。
用户于 2026-10-29 回复“继续，完成完整的复现”后，两次运行已经按该预算串行完成，
生成阶段分别为 55.453014 秒和 165.507818 秒，退出码均为 0。
实际授权保存在 `evidence/length-resource-authorization.json`，
终态为 `logs/length-large-tragen-status.json` 和 `logs/length-large-jedi-status.json`。

15k/20k 使用这两次新输出的前缀，原有 10k 结果和原始输出未被覆盖。
不要重复启动已经终结的原版作业；这些授权不覆盖其他数据集或新尝试。

## 完整缓存网格仍需明确授权

`results/physical/full-plan.json` 列出 600 个可用方法/策略/容量配置，已完成 36 个，
待运行 564 个。新增实测 5,640,000 次请求，加同量逻辑参考共 11,280,000 次请求；
请求 I/O 上界 46,202,880,000 字节，后端初始化 4,122,157,056 字节，
同时占用的工作文件上界 43,270,144 字节。预计测量约 28–160 分钟，
每个工作进程最多 100 秒、每配置 120 秒、整轮最多 4 小时，支持终止后续跑。

该预算超过用户 AGENTS.md 的 1,000,000 个案例上限，尚无匹配的人类批准。
`scripts/full_cache_campaign.py run --launch` 的拒绝路径已验证，未启动该网格。
得到实际批准后，才能在 `evidence/full-cache-resource-authorization.json` 记录
`human_approved`、原始 `human_message`、匹配的 `protocol`，
以及至少 11,280,000 的 `maximum_request_cases` 和 14,400 的 `maximum_campaign_seconds`。
不能根据已有 25k 授权推定批准本次网格。网格完成也不能消除缺失原版字段及硬件协议限制。

## 同步与报告

`RESULTS.md` 和 `results/completion-audit.json` 汇总当前状态。最终核查日志为
`logs/publication-status.json`；早期 `sweeps-status.json` 留有中断历史，不是当前任务仍在运行的证据。
本地是轻量镜像；大模型检查点、原版原始输出和完整逐请求 CSV 主要保存在虚拟机。
最终交付包由 `scripts/package_reproduction.py` 制作并逐文件核对 SHA-256，
实际覆盖范围和缺失文件以包内 `archive-manifest.json` 为准。它不包含大模型检查点、
环境或凭据，也不将整个论文目标标为完成。

`scripts/pull_snapshot.py metadata` 同步轻量报告；`arrays` 同步主实验数组。
两者应通过 `scripts/bounded.py --seconds 120` 执行。默认 64 KiB 分块，
超时时保留已经收到的字节，最终通过完整 SHA-256 后才解包。不要并发运行两个相同 kind 的传输。
