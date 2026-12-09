#!/usr/bin/env python3
"""Build a results report from observed artifacts, never from expected wins."""
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import save_json,current_field_result


def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def main():
    fields=[]
    for path in (ROOT/'results/main').glob('*/*/*/result.json'):
        r=json.loads(path.read_text())
        if current_field_result(r):
            fields.append(r)
    lookup={(r['dataset'],r['method'],r['field']):r for r in fields}
    lines=['# DiffGen 复现结果（持续更新）','',
           '本报告仅根据已落盘的真实输入、模型和实验输出生成。**完整复现仍在进行中**。',
           '论文子轨迹、ID 定义及部分指标口径不明确，以下数值对照是公开信息下的独立复现，不能宣称与作者完全同协议。详见 `docs/protocol.md`。','']
    data=[]
    for p in sorted((ROOT/'data/processed').glob('*.manifest.json')):
        d=json.loads(p.read_text())
        data.append([d['dataset'],d['records'],d['processed_sha256'][:16]+'...',str(d['field_mapping'].get('archive_member',d['field_mapping'].get('subtrace','')))])
    lines+=['## 实际输入','',table(['数据','记录数','处理后 SHA-256 前缀','来源片段'],data),'']
    gpu=ROOT/'evidence/gpu.json'
    if gpu.exists():
        g=json.loads(gpu.read_text())
        lines+=['## 环境验证','',f'- {g["gpu"]}，{g["total_vram_bytes"]/1024**3:.2f} GiB 显存，架构 sm_{g["capability"][0]}{g["capability"][1]}。',
                f'- PyTorch {g["torch"]} / CUDA {g["torch_cuda"]} / cuDNN {g["cudnn"]}。',
                f'- GPU 矩阵运算及反向传播通过，有限梯度：{g["finite_gradients"]}。','']
    cc=ROOT/'results/classifier/classifier_metrics.json'
    if cc.exists():
        c=json.loads(cc.read_text())
        rows=[[k,*[f'{v[f"{noise}_accuracy"]*100:.2f}%' for noise in ['clean','uniform','exponential']]] for k,v in c['results'].items()]
        lines+=['## 字段分类器','',f'从 32 种概率分布独立采样得到 6,400 个合成数组；训练 {c["train_cases"]}，测试 {c["test_cases"]}；噪声仅加在测试集，幅度定义见配置。','',table(['模型','干净测试','均匀噪声','指数噪声'],rows),'']
    routes=[]
    for r in sorted(fields,key=lambda r:(r['dataset'],r['field'])):
        if r['method']=='DiffGen':
            q=r['route']
            routes.append([r['dataset'],r['field'],q['route'],q['distribution'],f'{100*q["probability"]:.2f}%',f'{100*q["unique_ratio"]:.2f}%'])
    lines+=['## 实际 DiffGen 路由','',table(['数据','字段','路由','RF 预测分布','置信度','唯一值比例'],routes),'',
            '该路由未被强制调整为论文叙述的“Baleen ID→Histogram、Size→Lévy”。样本选择和未公开的分类器训练细节会影响结果。','']
    neural=[r for r in fields if r['method'] in ['DiffGen','Transformer','LSTM','RNN']]
    full=[]
    for ds in ['baleen','rocksdb','systor']:
        for method in ['DiffGen','Transformer','LSTM','RNN','TraceRAR','TRAGEN','JEDI']:
            present=[lookup.get((ds,method,f)) for f in ['Timestamp','ID','Size']]
            count=sum(r is not None for r in present)
            epochs=[str(len(r['model'].get('losses',[]))) for r in present if r and r['model']['kind'] in ['Transformer','LSTM','RNN']]
            full.append([ds,method,f'{count}/3','、'.join(epochs) if epochs else '-',
                         '有 10k 输出' if count==3 else '未完成'])
    lines+=['## 主实验完成情况','',f'神经网络/DiffGen 主实验已完成 {len(neural)}/36 个字段任务；含可用原版基线共 {len(fields)}/63 个字段。统计与分类字段不需要神经网络 epoch。','',
            table(['数据','方法','字段完成数','已训练神经字段的 epoch 数','状态'],full),'']
    paper=json.loads((ROOT/'evidence/paper-values.json').read_text())
    compare=[]
    comparison_rows=[]
    for item in paper['fidelity']:
        r=lookup.get((item['dataset'],item['method'],item['field']))
        if not r: continue
        value=r['metrics'][item['metric']]
        change=100*(value/item['paper_value']-1)
        compare.append([item['dataset'],item['field'],item['method'],item['metric'],item['paper_value'],f'{value:.6f}',f'{change:+.1f}%'])
        comparison_rows.append({**item,'reproduction_value':value,'numeric_difference_percent':change,
                                'protocol_match':'unproven; see docs/protocol.md'})
    if comparison_rows:
        with (ROOT/'results/paper-comparison.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(comparison_rows[0]))
            w.writeheader(); w.writerows(comparison_rows)
    lines+=['## 论文明确给出的数值对照','',
            '论文值取自 p.457 正文，未从柱状图猜数。MSE 使用原始输入的 Z-score；MMD 使用线性无偏 RBF 估计。论文未给出对应口径，因此差值只表示数值差异。','',
            table(['数据','字段','方法','指标','论文','本次','数值变化'],compare),'',
            '原始输入、神经模型的后处理前后数组、原版生成器原始输出及每字段指标均保留。MMD² 的采样置信区间保存在结果 JSON 中；截断后的 MMD=0 不等于两分布相同。','']
    original=[]
    for p in sorted((ROOT/'results/original').glob('*/*/*-result.json')):
        d=json.loads(p.read_text())
        original.append([d['dataset'],d['method'],d.get('stage','generation' if p.name=='generation-result.json' else 'analyze+generate'),d.get('returncode','见作业退出码'),d.get('generated_records',d.get('output_records','-'))])
    lines+=['## 原版统计基线','',table(['数据','基线','阶段','退出码','生成记录数'],original),'',
            '表中保留失败尝试和后续成功尝试；完成数以主实验实际 10k 输出为准。TraceRAR 采用原版生成器，启动兼容补丁仅跳过分析模式无须执行的超线程/IRQ 配置。它先复制输入前缀，因此评估只取后续新采样的 10k 条，原始全输出保留。',
            'Baleen TRAGEN 的 7,000 万对象预采样已在用户批准的 6 GiB/30 分钟预算内完成；原版生成耗时见 generation-result.json。RocksDB/Systor 的 10k 输入不足以越过 TRAGEN/JEDI 固定 10 GB 预热，原版建模器失败。Baleen JEDI 最初因 int(req_rate) 模零被预检拦住；后来通过原版请求率参数设置为 1，再按记录的比例换回秒，完成了独立获批的 2,000 万对象/1,000 万步混合运行。概率模型及生成器源码未改，外部预算计数器禁止追加对象池。',
            'Systor TraceRAR 虽生成 10k 条，但时间戳误差极大；输入保留了非单调时间戳，原版无符号时间差处理与之不兼容。该输出保留为异常结果，不当作正常时序基线。','']
    readiness_path=ROOT/'results/baseline-readiness.json'
    if readiness_path.exists():
        readiness=json.loads(readiness_path.read_text())
        readiness_rows=[]
        for item in readiness['datasets']:
            readiness_rows.append([
                item['dataset'],item['first_seen_unique_footprint_decimal_kb']/1e6,
                item['warmup_crossed_at_record'] or '无法达到',
                item['records_left_after_warmup'] if item['records_left_after_warmup'] is not None else '-',
                item['backwards_timestamp_steps'],
            ])
        lines += [table(['数据','首次出现对象总量（GB）','达到 10 GB 的记录位置','预热后剩余记录','时间戳倒退次数'],
                        readiness_rows),'',
                  '此处采用原版适配器的十进制 KB 单位，并在对象首次出现时累计大小。Baleen 的原版描述符只统计预热后的 2,070 条记录；'
                  'RocksDB/SYSTOR 的整个 10k 前缀也不足以完成固定预热。增加算力或重跑不能解决这个输入条件。'
                  '核对脚本、上游源码行号和哈希保存在 results/baseline-readiness.json。','']
    cache=[]
    for p in sorted((ROOT/'results/cache').glob('*-differences.csv')):
        groups={}
        for r in csv.DictReader(p.open()):
            groups.setdefault((r['dataset'],r['method']),[]).append(float(r['absolute_difference_pp']))
        for (ds,m),v in groups.items(): cache.append([ds,m,f'{sum(v)/len(v):.4f}',len(v)])
    if cache:
        lines+=['## CacheSim 原始策略的逻辑命中率','',table(['数据','方法','平均绝对差（百分点）','策略×容量点'],cache),'',
                '每条记录作为一个对象请求，容量按参考对象集合比例固定。此部分只复用 CacheSim 策略核心，不包含物理 SSD/HDD I/O。缺少物理延迟结果时，不填充 Table 3 的 Average Latency。','']
    storage=ROOT/'evidence/storage-inventory.json'
    direct=ROOT/'evidence/direct-io-preflight.json'
    smoke=ROOT/'results/physical/smoke/result.json'
    if storage.exists():
        rows=[]
        for drive in json.loads(storage.read_text())['windows']['physical_disks']:
            rows.append([drive['DeviceId'],drive['FriendlyName'],drive['MediaType'],drive['BusType'],f'{drive["Size"]/1e12:.2f} TB'])
        lines+=['## 磁盘 I/O 验证','',table(['磁盘','型号','系统报告的介质','接口','容量'],rows),'',
            'C、D 属于三星 SSD；E、F 属于 USB 外置盘。外置盘是否为旋转机械介质尚未确认。原来的 WSL /mnt/f 失效，已在项目 scratch/host-usb 路径重新挂载既有 F: 卷；没有改动分区或持久挂载配置。','']
        if direct.exists():
            d=json.loads(direct.read_text())
            lines += [f'两个小文件直接 I/O 预检：{"通过" if d["all_direct_io_passed"] else "未通过"}。O_DIRECT 只证明此调用路径可用，不能单独证明所有访问绕过了宿主机缓存。','']
        if smoke.exists():
            s=json.loads(smoke.read_text())
            lines += [f'六策略文件回放预检：{"通过" if s.get("passed") else "未通过"}，已测请求 {s.get("total_measured_requests",0)}。该预检只使用固定小样例，完整 10k 对象轨迹的后续实测见下节。','']
    physical_path=ROOT/'results/physical/object-cache-summary.csv'
    physical_audit_path=ROOT/'results/physical/object-audit.json'
    physical_audit=json.loads(physical_audit_path.read_text()) if physical_audit_path.exists() else {}
    if physical_path.exists():
        physical_rows=list(csv.DictReader(physical_path.open()))
        groups={}
        for row in physical_rows:
            groups.setdefault((row['dataset'],row['method']),[]).append(row)
        measured=[]
        for (dataset,method),items in sorted(groups.items()):
            requests=sum(int(item['requests']) for item in items)
            mean=sum(float(item['mean_latency_ms'])*int(item['requests']) for item in items)/requests
            measured.append([dataset,method,len(items),requests,f'{mean:.6f}'])
        lines += ['## 完整 10k 轨迹的文件回放','',
                  table(['数据','方法','策略数','实际请求数','平均请求时长（ms）'],measured),'',
                  f'原始逐请求时长与逻辑命中数核对：{physical_audit.get("verified_cases",0)}/36 个配置，'
                  f'{physical_audit.get("verified_measured_requests",0)} 次实测请求。每个配置使用全部 10k 记录。',
                  '协议为 6% 对象容量、只读 4 KiB 对象、按 ID 排序压缩地址；未回放原 Size、读写类型和原始地址间隔。'
                  'WSL 宿主机缓存及 USB 介质类型仍有限制，不能将这张表称为论文 Table 3 的 SSD/HDD 等价复现。','']
    audit_path=ROOT/'results/output-audit.json'
    audit=json.loads(audit_path.read_text()) if audit_path.exists() else {}
    parameter_path=ROOT/'results/parameter-study.csv'
    parameter_rows=list(csv.DictReader(parameter_path.open())) if parameter_path.exists() else []
    length_path=ROOT/'results/length-sensitivity.csv'
    length_rows=list(csv.DictReader(length_path.open())) if length_path.exists() else []
    routing_path=ROOT/'results/routing-sensitivity.csv'
    routing_rows=list(csv.DictReader(routing_path.open())) if routing_path.exists() else []
    neural_length_rows=[r for r in length_rows if r['method'] in ['DiffGen','Transformer','LSTM','RNN']]
    original_length_rows=[r for r in length_rows if r['method'] in ['TraceRAR','TRAGEN','JEDI']]
    long_runs=[]
    for method in ['TRAGEN','JEDI']:
        path=ROOT/f'results/sweeps/upstream-length/baleen/{method}/generation-result.json'
        if path.exists():
            result=json.loads(path.read_text())
            long_runs.append([method,result['output_records'],f'{result["generation_seconds"]:.3f}',
                              result['resource_counter']['popularity_draws']])
    lines+=['## 参数与敏感性实验','',
        f'- Table 2：已保存 {len(list((ROOT/"results/sweeps/parameters").glob("*/result.json")))}/26 个配置结果，{len(parameter_rows)}/45 个训练损失点。使用完整 Baleen 10k Timestamp；论文未指定具体字段和全部中间网格值。1–15 epoch 的点来自同一条 15 epoch 训练轨迹的实际 epoch 端点。',
        f'- Fig.8：四个神经/DiffGen 方法已保存 {len(neural_length_rows)}/60 个字段结果；三个原版统计基线已保存 {len(original_length_rows)}/45 个字段结果。异长比较使用明确命名的全分位数 MSE 和子采样 MMD，不能当作未定义的论文 MSE 的同口径值。前缀复用没有独立计时；TraceRAR 的合并分析/生成耗时也不冒充纯生成耗时。',
        f'- Figs.9–10：已保存 {len(routing_rows)}/57 个字段结果。固定输入、随机种子、权重且路由相同时复用同一实际输出和测量时间，未伪造独立计时重复。',
        f'- 实物审计：{audit.get("case_count",0)} 项数组/合并 CSV/检查点/路由哈希核对，状态 {"通过" if audit.get("passed") else "待完成"}。审计不代表缺失方法或物理时延已完成。','']
    if original_length_rows:
        coverage=[]
        for method in ['TraceRAR','TRAGEN','JEDI']:
            present=sorted({int(r['length']) for r in original_length_rows if r['method']==method})
            coverage.append([method,'、'.join(map(str,present)) or '-',f'{len(present)}/5'])
        lines += [table(['原版基线','已有长度','长度覆盖'],coverage),'']
    if long_runs:
        lines += [table(['新增原版运行','输出记录','生成阶段秒数','受限对象采样数'],long_runs),'',
                  '两次 25k 运行经用户于 2026-10-29 明确继续后执行，原有 10k 结果未被覆盖。'
                  '15k/20k 为新 25k 输出的前缀，其保真度可计算，但没有独立生成耗时。','']
    if parameter_rows:
        best=[]
        for key in dict.fromkeys(r['parameter'] for r in parameter_rows):
            candidates=[r for r in parameter_rows if r['parameter']==key]
            row=min(candidates,key=lambda r:float(r['final_train_MSE']))
            best.append([key,row['value'],f'{float(row["final_train_MSE"]):.6g}',row['paper_optimal']])
        lines += [table(['参数','本次最低训练损失的取值','训练 MSE','论文选择'],best),'',
                  '以上是在明确训练配置下观察到的训练损失，不是测试集泛化结论，也没有据此改动主实验默认配置。','']
    full_cache_path=ROOT/'results/physical/full-plan.json'
    full_cache=json.loads(full_cache_path.read_text()) if full_cache_path.exists() else {}
    if full_cache:
        lines += ['## 完整缓存网格计划','',
                  f'全部可用方法 × 六策略 × 五容量：{full_cache["configuration_count"]} 个配置，'
                  f'已有 {full_cache["complete_configurations"]} 个配置，待运行 {full_cache["pending_configurations"]} 个。',
                  f'新增磁盘请求 {full_cache["new_measured_requests"]} 次，加逻辑参考共 '
                  f'{full_cache["new_total_request_cases"]} 次请求。'
                  '该预算超过 AGENTS.md 的 100 万上限，新运行器必须得到匹配预算的明确授权后才能启动。'
                  '此前两个 25k 原版对象池的授权不扩展到此网格。','']
    figure_manifest=ROOT/'results/figures/manifest.json'
    if figure_manifest.exists():
        figures=json.loads(figure_manifest.read_text())
        lines += ['## 复现图表与结论核对','',
                  f'已生成 {figures["figure_count"]} 组 SVG/PDF/PNG 图表及逐图源数据，入口为 results/figures/README.md。',
                  'Mac 预览已逐图检查标题、坐标、图例与缺失格，记录见 docs/figure-qa.md。',
                  '逐项结论对照见 docs/claim-assessment.md；Table 3 形状的原始单位与标准化误差分别保存于 '
                  'results/cache/utility-hr.csv 和 results/physical/utility-latency.csv。'
                  '缺失方法、未测时延和复用时间不以插值填补。','']
    claim_path=ROOT/'results/claim-assessment.json'
    if claim_path.exists():
        claim=json.loads(claim_path.read_text())
        lines += [f'现有 {claim["observed_comparisons"]} 项基线字段/指标对照中，DiffGen 有 '
                  f'{claim["diffgen_better"]} 项更好、{claim["ties"]} 项近似相等，'
                  f'更好比例 {claim["diffgen_better_percent"]:.2f}%。'
                  '该分母和输入/指标协议与论文不同，本次没有验证论文报告的优势比例。','']
    length_note=('七种方法的全部 105 个长度字段输出已齐全；部分原版点仍无独立生成计时。'
                 if len(neural_length_rows)==60 and len(original_length_rows)==45 else
                 f'长度输出尚缺 {105-len(length_rows)} 个字段；见长度覆盖表。')
    lines+=['## 尚需完成','',
            f'- 缺失的 {63-len(fields)} 个原版基线字段及其完整曲线。',
            '- 六种缓存策略的完整回放对照及物理 SSD/HDD 平均延迟。',
            '- '+length_note,
            '- 原文公开结论已逐项对照；仍需补足未公开设置和硬件协议证据。','',
            '完整目标未通过审计前，不把环境成功、通过测试、某个单字段完成或局部指标接近论文当作完整复现成功。','']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines))
    save_json(ROOT/'results/completion-audit.json',{'target_complete':False,'real_datasets':len(data),
              'main_fields_complete':len(neural),'main_fields_required':36,'original_runs_observed':len(original),
              'all_method_fields_complete':len(fields),'all_method_fields_required':63,
              'physical_latency_verified':False,'parameter_checkpoints_verified':audit.get('parameter_checkpoints_verified',0),
              'declared_physical_core_cases_verified':physical_audit.get('verified_cases',0),
              'declared_physical_core_complete':physical_audit.get('core_cases_complete',False),
              'all_available_physical_configurations_required':full_cache.get('configuration_count',0),
              'all_available_physical_configurations_complete':full_cache.get('complete_configurations',0),
              'new_physical_request_budget_pending':full_cache.get('new_total_request_cases',0),
              'figure_groups_generated':figures['figure_count'] if figure_manifest.exists() else 0,
              'length_fields_verified':audit.get('length_fields_verified',0),'routing_fields_verified':audit.get('routing_fields_verified',0),
              'original_length_fields_verified':audit.get('original_length_fields_verified',0),
              'all_method_length_fields_verified':audit.get('length_fields_verified',0)
                  +audit.get('original_length_fields_verified',0),
              'full_parameter_sweeps_verified':bool(audit.get('passed')) and audit.get('parameter_loss_points_verified')==45,
              'original_length_fields_observed':len(original_length_rows),
              'all_method_length_outputs_complete':len(neural_length_rows)==60 and len(original_length_rows)==45,
              'all_method_length_sweeps_complete':len(neural_length_rows)==60 and len(original_length_rows)==45
                  and all(r['generation_seconds'] not in ['',None] for r in original_length_rows)})
    print(f'Report generated: {len(neural)}/36 main fields, {len(comparison_rows)} paper-value comparisons')


if __name__=='__main__': main()
