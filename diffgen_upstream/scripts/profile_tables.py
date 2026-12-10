#!/usr/bin/env python3
"""Utility tables and a readable report for the separate coordinate profile."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import save_json,sha256
from diffgen.metrics import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-summary", type=Path, default=ROOT/'results/physical/scale-adapted/full-summary.csv')
    parser.add_argument("--field-audit", type=Path, default=ROOT/'results/scale-adapted/output-audit.json')
    parser.add_argument("--output", type=Path, default=ROOT/'results/scale-adapted')
    args = parser.parse_args()
    profile = args.output
    profile.mkdir(parents=True, exist_ok=True)
    audit = json.loads(args.field_audit.read_text())
    path = args.cache_summary
    cache_audit=json.loads(path.with_name('full-audit.json').read_text())
    if not audit['passed'] or audit['verified_main_fields']!=63:
        raise ValueError('Complete field audit required')
    if not cache_audit['all_available_configurations_complete'] or cache_audit['verified_configurations']!=720:
        raise ValueError('All 720 object-cache configurations must be physically verified before this table')
    frame=pd.read_csv(path)
    if len(frame)!=720 or frame.duplicated(['dataset','method','policy','capacity_objects']).any():
        raise ValueError('Duplicate or missing utility configuration')
    print('Report budget: 252 method/policy/quantity comparisons of five observed capacity points; '
          '2016 RBF evaluations, no new training or I/O replay.',flush=True)
    rows=[]
    for (dataset,policy),group in frame.groupby(['dataset','policy']):
        real=group[group.method=='Real'].set_index('capacity_objects').sort_index()
        if len(real)!=5:raise ValueError('Five real capacity observations required')
        for method,values in group[group.method!='Real'].groupby('method'):
            aligned=values.set_index('capacity_objects').loc[real.index]
            if len(aligned)!=5:raise ValueError('Five generated capacity observations required')
            for quantity,column,scale,unit in [('HR','hit_ratio',100.,'percentage_points'),('AL','mean_latency_ms',1.,'milliseconds')]:
                x=real[column].to_numpy()*scale;y=aligned[column].to_numpy()*scale
                d=y-x;m=metrics(x,y)
                rows.append({'dataset':dataset,'policy':policy,'method':method,'quantity':quantity,
                    'capacity_points':5,'raw_unit':unit,'raw_MSE':float(np.mean(d*d)),
                    'raw_MAE':float(np.mean(abs(d))),'raw_ED':float(np.linalg.norm(d)),
                    **{'reference_zscore_'+k:m[k] for k in ['MSE','MAE','ED','MMD']},
                    'comparison_profile':'scale-adapted','payload_protocol':'fixed_4KiB_readonly_object',
                    'latency_protocol':'WSL_file_IO_single_trial','paper_protocol_equivalence':False})
    data=pd.DataFrame(rows)
    if len(data)!=252:raise ValueError('Unexpected full utility table shape')
    data.to_csv(profile/'object-utility.csv',index=False)
    mean_rows=[]
    for quantity in ['HR','AL']:
        for (dataset,method),values in data[data.quantity==quantity].groupby(['dataset','method']):
            mean_rows.append({'dataset':dataset,'method':method,'quantity':quantity,
                              'mean_absolute_difference':float(values.raw_MAE.mean()),'policies':len(values)})
    pd.DataFrame(mean_rows).to_csv(profile/'object-utility-summary.csv',index=False)
    lines=['# 尺度适配口径的实测结果','',
        '此口径在生成前固定输入坐标，保留 TRAGEN/JEDI 原版模型和生成器源码；'
        '有效预热、分箱和容量尺度随单位改变，因此不与默认运行或作者设置混写。'
        '详细规则见 [实验协议](../../docs/scale-adapted-protocol.md)。','',
        f'字段矩阵：{audit["verified_main_fields"]}/63；独立核对原版生成：6/6；'
        f'对象缓存配置：{cache_audit["verified_configurations"]}/720。','',
        f'有效输入的 {audit["valid_input_comparisons"]} 项基线指标比较中，DiffGen 有 '
        f'{audit["valid_input_wins"]} 项更好、{audit["valid_input_ties"]} 项近似相等，'
        f'更好比例 {audit["valid_input_win_percent"]:.2f}%。'
        '这不支持本次独立口径已经复现论文 95.2% 优势的说法。','',
        'SYSTOR TraceRAR Timestamp 的无符号时间差异常仍保留原值；'
        '只有该字段的四项指标从有效输入汇总中去掉，没有隐藏整条轨迹。','',
        '## 实物与表格','',
        '- `fidelity.csv`：63 个字段的全部重算指标、数据口径及输入兼容标记。',
        '- `timing.csv`：实际生成时间与可分离的建模时间；合并字段时间的分摊见原始 JSON。',
        '- `pairwise-comparisons.csv`：全部 216 项指标比较及有效汇总的纳入标记。',
        '- `object-utility.csv`：六策略 × 三数据集 × 七方法的 HR/AL 误差，各基于五个容量点。',
        '- `output-audit.json`：数组、原始生成输出、未修改源码、单位还原与指标重算的证据。','',
        'HR 原始单位为百分点；AL 为毫秒。标准化指标另列，不能把自选缩放后的数值当作论文 Table 3。'
        '对象缓存网格每条记录读取 4 KiB，仍不回放原 Size；Windows 原生 Size 回放在独立目录执行，'
        '不把其无缓冲属性追溯到这张 WSL 表。','',
        '默认原版失败和已成功的默认 Baleen 输出保留在 `results/original` 与 `results/main`。'
        '所有公共模型只复用同一真实数组，未伪造新的计时重复。']
    (profile/'README.md').write_text('\n'.join(lines)+'\n')
    save_json(profile/'report-audit.json',{'passed':True,'profile':'scale_adapted_coordinates_v1',
        'field_rows':63,'physically_verified_object_configurations':720,'utility_comparisons':len(data),
        'source':str(path),'source_sha256':sha256(path),
        'paper_protocol_equivalence':False,'size_aware_native_replay_included':False})
    print('Scale profile report saved: 63 fields, 720 verified configurations, 252 utility comparisons.',flush=True)


if __name__=='__main__':main()
