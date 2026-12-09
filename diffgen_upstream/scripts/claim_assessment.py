#!/usr/bin/env python3
"""Assess paper claims against materialized results without retuning the protocol."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import save_json, sha256


def main():
    fidelity = pd.read_csv(ROOT / 'results/fidelity.csv')
    timings = pd.read_csv(ROOT / 'results/timing.csv')
    lookup = fidelity.set_index(['dataset', 'method', 'field'])
    comparisons = []
    for row in fidelity.itertuples(index=False):
        if row.method == 'DiffGen':
            continue
        diffgen = lookup.loc[(row.dataset, 'DiffGen', row.field)]
        for metric in ['MSE', 'MMD', 'ED', 'MAE']:
            x, y = float(diffgen[metric]), float(getattr(row, metric))
            comparisons.append({
                'dataset': row.dataset, 'field': row.field, 'baseline': row.method, 'metric': metric,
                'diffgen': x, 'baseline_value': y, 'diffgen_better': x < y and not np.isclose(x, y),
                'tie': bool(np.isclose(x, y)), 'paper_protocol_match': False,
            })
    results = pd.DataFrame(comparisons)
    results.to_csv(ROOT / 'results/observed-pairwise-comparisons.csv', index=False)
    timing_rows = []
    for baseline in ['Transformer', 'LSTM', 'RNN']:
        for key in ['train_seconds', 'generation_seconds']:
            values = []
            for dataset in ['baleen', 'rocksdb', 'systor']:
                a = timings[(timings.dataset == dataset) & (timings.method == 'DiffGen')][key].iloc[0]
                b = timings[(timings.dataset == dataset) & (timings.method == baseline)][key].iloc[0]
                values.append(1 - a / b)
            timing_rows.append({'baseline': baseline, 'quantity': key,
                                'mean_per_dataset_reduction_percent': float(np.mean(values) * 100)})
    parameter = pd.read_csv(ROOT / 'results/parameter-study.csv')
    best = [values.loc[values.final_train_MSE.idxmin()].to_dict()
            for _, values in parameter.groupby('parameter', sort=False)]
    theta = pd.read_csv(ROOT / 'results/routing-sensitivity.csv')
    theta_flat = bool(theta[theta.parameter == 'theta'].groupby('field').MSE.nunique().eq(1).all())
    required = [f'results/sweeps/length/{m}/{n}/result.json'
                for m in ['DiffGen', 'Transformer', 'LSTM', 'RNN', 'TraceRAR', 'TRAGEN', 'JEDI']
                for n in [5000, 10000, 15000, 20000, 25000]]
    length_complete = all((ROOT / name).exists() for name in required)
    record = {
        'observed_comparisons': len(results), 'diffgen_better': int(results.diffgen_better.sum()),
        'ties': int(results.tie.sum()),
        'diffgen_better_percent': float(results.diffgen_better.mean() * 100),
        'paper_reported_better_percent': 95.2,
        'denominator_note': 'Available baseline-field-metric comparisons only; not the paper 252-case denominator.',
        'timing': timing_rows, 'observed_parameter_minima': best,
        'theta_MSE_flat_on_this_input': theta_flat, 'all_35_length_outputs_materialized': length_complete,
        'paper_claims_equivalently_reproduced': False,
        'input_sha256': {dataset: sha256(ROOT / f'data/processed/{dataset}.csv')
                         for dataset in ['baleen', 'rocksdb', 'systor']},
    }
    save_json(ROOT / 'results/claim-assessment.json', record)
    lines = [
        '# 论文结论与本次观测的逐项对照', '',
        '本报告评价已经运行的独立实现，不把未公开协议推测为作者设置。', '',
        '| 论文结论 | 本次证据 | 判断 |', '| --- | --- | --- |',
        f'| RF 在五个分类器中最稳健 | 固定 1,920 测试数组上，RF 干净准确率 79.38%，两类噪声下也最高 | 当前合成语料内支持；不代表作者测试集同口径 |',
        f'| DiffGen 在 95.2% 情况更好 | 可用的 {len(results)} 个基线字段/指标对照中，'
        f'{int(results.diffgen_better.sum())} 项更好，{int(results.tie.sum())} 项近似相等 | '
        f'本次观测更好比例 {results.diffgen_better.mean()*100:.2f}%；分母和协议不同，不能复述论文优势已被验证 |',
        '| Baleen ID 使用 Histogram、Size 使用 Levy | 实际路由为 ID 连续模型、Size 直方图；'
        'ID 唯一值比例 20.79% | 与原文叙述不同，未强行修改阈值 |',
        '| 原版基线适用于三个 10k 前缀 | RocksDB/SYSTOR 不满足固定 10GB 预热 | '
        '12 个字段缺失；这是原版输入兼容失败，不能以替代算法充数 |',
        '| Table 2 默认值是最优选择 | 45 个实际训练损失点的最低值与若干论文默认值不同 | '
        '无独立测试集，训练损失最小也不能用来宣称泛化最优 |',
        f'| 增大 theta 改变精度与成本 | 当前输入 theta 扫描 MSE 是否全平：{theta_flat} | '
        '本次 RF 置信度区间没有触发相同的路由变化，未复现论文趋势 |',
        f'| 七种方法支持 5k-25k 生成 | 35 个长度输出是否齐全：{length_complete} | '
        '保真度可逐长度计算；部分原版点来自前缀复用，没有独立计时 |',
        '| 六策略 SSD/HDD 时延保真度 | 已有 36 个完整 10k 对象回放，Table 3 形状的 HR/AL 表已导出 | '
        '全方法五容量网格、Size/读写映射及确切 HDD 条件仍未满足 |',
        '| RTX3090 GPU 加速比例 | 当前 GPU 为 RTX5060 Laptop，CPU 基准不同 | '
        '记录本机实测，不声称复现作者硬件加速比例 |', '',
        '## 本机神经基线耗时对照', '',
        '| 基线 | 项目 | 三数据集逐项相对减少的均值 |',
        '| --- | --- | --- |',
    ]
    for row in timing_rows:
        lines.append(f'| {row["baseline"]} | {row["quantity"]} | '
                     f'{row["mean_per_dataset_reduction_percent"]:.2f}% |')
    lines += ['', '上述百分比只比较本实现记录的对应 GPU 路径，不能与作者 CPU/RTX3090 结果等价。', '',
              '## 复现结论', '',
              '完整的公开材料独立复现研究可以报告支持项、反例、缺失项与执行失败；'
              '只有所有要求都有实物证据时，才将整体目标标为完成。当前不满足这个条件。']
    (ROOT / 'docs/claim-assessment.md').write_text('\n'.join(lines) + '\n')
    print(f'Claim assessment saved: {len(results)} observed comparisons, {length_complete=}.', flush=True)


if __name__ == '__main__':
    main()
