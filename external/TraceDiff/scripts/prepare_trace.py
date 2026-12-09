import os
import json
import argparse
import numpy as np
from tqdm import tqdm


def bin_by_quantiles(values, n_bins):

    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return np.array([], dtype=np.int64)
    q = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.percentile(values, q))
    if len(edges) <= 2:
        return np.zeros(len(values), dtype=np.int64)
    return np.digitize(values, edges[1:-1], right=False).astype(np.int64)


def stratified_sample_indices(features, n_samples, n_bins, seed):

    rng = np.random.default_rng(seed)
    total = len(features)
    if n_samples >= total:
        return list(range(total))

    wr_vals = [f['write_ratio'] for f in features]
    size_vals = [f['log_size_mean'] for f in features]

    wr_bin = bin_by_quantiles(wr_vals, n_bins)
    size_bin = bin_by_quantiles(size_vals, n_bins)

    groups = {}
    for i in range(total):
        key = (int(wr_bin[i]), int(size_bin[i]))
        groups.setdefault(key, []).append(i)

    sampled = []
    for indices in groups.values():
        frac = len(indices) / total
        count = max(1, int(round(n_samples * frac)))
        count = min(count, len(indices))
        sampled.extend(rng.choice(indices, size=count, replace=False).tolist())

    if len(sampled) > n_samples:
        sampled = rng.choice(sampled, size=n_samples, replace=False).tolist()
    elif len(sampled) < n_samples:
        remaining = [i for i in range(total) if i not in sampled]
        if remaining:
            extra = rng.choice(remaining, size=n_samples - len(sampled), replace=False).tolist()
            sampled.extend(extra)

    return sampled[:n_samples]


def summarize(features, indices, feat_name):

    vals = np.array([features[i][feat_name] for i in indices], dtype=np.float64)
    if vals.size == 0:
        return {'count': 0, 'mean': None, 'std': None, 'p10': None, 'p50': None, 'p90': None}
    return {
        'count': int(vals.size), 'mean': float(np.mean(vals)), 'std': float(np.std(vals)),
        'p10': float(np.percentile(vals, 10)), 'p50': float(np.percentile(vals, 50)),
        'p90': float(np.percentile(vals, 90)),
    }


def split_trace(input, output_dir, segment_size=2500, prefix='seg',
                train_ratio=0.8, val_ratio=0.1, test_ratio=0.1,
                data_ratio=1.0, random_seed=42,
                stratify=True, n_bins=5, min_group_size=3,
                save_distribution_report=True):


    output_dir = os.path.abspath(output_dir)
    data_root = os.path.dirname(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    print(f"[1/5] 正在读取完整数据: {input} ... ")

    try:
        raw_data = np.loadtxt(input, delimiter=',', dtype=str)
    except Exception as e:
        print(f"读取 CSV 时出错：{e}, 尝试默认分隔符")
        raw_data = np.loadtxt(input, dtype=str)

    total_rows = len(raw_data)
    print(f"  原始数据总行数：{total_rows}")

    numeric_data = np.zeros((total_rows, 5), dtype=np.float64)
    for i in range(total_rows):
        numeric_data[i, 0] = float(raw_data[i, 0])
        type_str = raw_data[i, 1].strip().upper()
        numeric_data[i, 1] = 0.0 if (type_str == 'R' or type_str == '0') else 1.0
        numeric_data[i, 2] = float(raw_data[i, 2])
        numeric_data[i, 3] = float(raw_data[i, 3])
        numeric_data[i, 4] = float(raw_data[i, 4])
    print("  ✓ 数据转换完成")

    print("[2/5] 统计全局归一化参数...")
    global_time_span = float(numeric_data[-1, 0] - numeric_data[0, 0]) or 1.0
    global_max_capacity = max(np.max(numeric_data[:, 2]), np.max(numeric_data[:, 4])) or 1.0
    global_max_size = np.max(numeric_data[:, 3]) or 1.0

    stats = {
        'max_time': global_time_span,
        'max_capacity': global_max_capacity,
        'max_size': global_max_size,
        'mean_log_start': float(np.mean(np.log1p(numeric_data[:, 2]))),
        'std_log_start': float(np.std(np.log1p(numeric_data[:, 2]))) or 1.0,
        'mean_log_size': float(np.mean(np.log1p(numeric_data[:, 3]))),
        'std_log_size': float(np.std(np.log1p(numeric_data[:, 3]))) or 1.0,
        'data_ratio_used': data_ratio,
        'total_rows_full': total_rows
    }
    stats_file = os.path.join(data_root, 'normalization_stats.json')
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"  ✓ 归一化参数已保存：{stats_file}")

    num_segments_full = total_rows // segment_size
    remainder = total_rows % segment_size
    print(f"[3/5] 拆分完整片段: {num_segments_full} 个 (丢弃余数 {remainder} 行)")

    segment_paths = []
    segment_features = []

    for i in tqdm(range(num_segments_full), desc='Generating & Featurizing'):
        start_idx = i * segment_size
        end_idx = start_idx + segment_size
        seg = numeric_data[start_idx:end_idx]

        out_path = os.path.join(output_dir, f"{prefix}_{i}.csv")
        np.savetxt(out_path, seg, delimiter=',', fmt='%.0f')
        segment_paths.append(os.path.relpath(out_path, data_root))

        wr = float(np.mean(seg[:, 1] == 1.0))
        size_m = float(np.mean(seg[:, 3]))

        segment_features.append({
            'write_ratio': wr,
            'log_size_mean': np.log1p(size_m),
            'size_mean': size_m
        })

    selected_indices = list(range(num_segments_full))
    if data_ratio < 1.0:
        n_target = max(1, int(num_segments_full * data_ratio))
        print(f"[4/5] 启用全局二维分层采样：从 {num_segments_full} 中抽取 {n_target} 个 ({data_ratio*100:.0f}%) ...")
        print(f"       分层特征: write_ratio + size_mean (n_bins={n_bins})")
        selected_indices = stratified_sample_indices(segment_features, n_target, n_bins, seed=random_seed+100)
        segment_paths = [segment_paths[i] for i in selected_indices]
        segment_features = [segment_features[i] for i in selected_indices]
        num_segments = len(selected_indices)
        print(f"  ✓ 采样完成，有效片段数：{num_segments}")
    else:
        num_segments = num_segments_full
        print(f"[4/5] data_ratio=1.0，跳过采样，直接使用全部 {num_segments} 个片段")

    print(f"  正在划分训练集/验证集/测试集...")

    if stratify:
        wr_bin = bin_by_quantiles([f['write_ratio'] for f in segment_features], n_bins)
        size_bin = bin_by_quantiles([f['log_size_mean'] for f in segment_features], n_bins)

        group_to_indices = {}
        for i in range(num_segments):
            key = (int(wr_bin[i]), int(size_bin[i]))
            group_to_indices.setdefault(key, []).append(i)

        print(f"  ✓ 二维联合分组完成，共 {len(group_to_indices)} 个非空组")

        if min_group_size > 1:
            small = [k for k, v in group_to_indices.items() if len(v) < min_group_size]
            if small:
                print(f"  发现 {len(small)} 个小样本组 (< {min_group_size})，执行合并...")
                sorted_keys = sorted(group_to_indices.keys())
                for k in small:
                    if k not in group_to_indices: continue
                    target, min_d = None, float('inf')
                    for other in sorted_keys:
                        if other == k or len(group_to_indices.get(other, [])) < min_group_size: continue
                        d = abs(k[0]-other[0]) + abs(k[1]-other[1])
                        if d < min_d: min_d, target = d, other
                    if target:
                        group_to_indices[target].extend(group_to_indices.pop(k))

        rng = np.random.default_rng(random_seed)
        train_ids, val_ids, test_ids = [], [], []
        for idxs in group_to_indices.values():
            g = len(idxs); t = int(round(g * train_ratio)); v = int(round(g * val_ratio))
            t, v = min(max(t,0), g), min(max(v,0), g-t)
            rng.shuffle(idxs)
            train_ids.extend(idxs[:t]); val_ids.extend(idxs[t:t+v]); test_ids.extend(idxs[t+v:])
    else:
        rng = np.random.default_rng(random_seed)
        indices = rng.permutation(num_segments).tolist()
        n_t, n_v = int(num_segments*train_ratio), int(num_segments*val_ratio)
        train_ids, val_ids, test_ids = indices[:n_t], indices[n_t:n_t+n_v], indices[n_t+n_v:]

    rng = np.random.default_rng(random_seed + 1)
    for ids in [train_ids, val_ids, test_ids]: rng.shuffle(ids)

    def write_idx(path, indices):
        with open(path, 'w') as f:
            for i in indices: f.write(f'{segment_paths[i]} 0\n')

    write_idx(os.path.join(data_root, 'train_idx.txt'), train_ids)
    write_idx(os.path.join(data_root, 'val_idx.txt'), val_ids)
    write_idx(os.path.join(data_root, 'test_idx.txt'), test_ids)
    print(f"[5/5] ✓ 索引已保存: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")

    if save_distribution_report:
        report = {
            'config': {'segment_size': segment_size, 'data_ratio': data_ratio, 'n_bins': n_bins, 'min_group_size': min_group_size,
                       'train_ratio': train_ratio, 'val_ratio': val_ratio, 'test_ratio': test_ratio, 'seed': random_seed},
            'counts': {'total_full': num_segments_full, 'sampled_used': num_segments,
                       'train': len(train_ids), 'val': len(val_ids), 'test': len(test_ids)},
            'stratified_features': {
                'write_ratio': {s: summarize(segment_features, ids, 'write_ratio') for s, ids in [('train',train_ids),('val',val_ids),('test',test_ids)]},
                'size_mean': {s: summarize(segment_features, ids, 'size_mean') for s, ids in [('train',train_ids),('val',val_ids),('test',test_ids)]}
            },
            'output_files': {'train_idx': 'train_idx.txt', 'val_idx': 'val_idx.txt', 'test_idx': 'test_idx.txt'}
        }
        rpt_path = os.path.join(data_root, 'split_distribution_report.json')
        with open(rpt_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print("\n📊 分布对比:")
        print("=" * 60)
        for feat in ['write_ratio', 'size_mean']:
            print(f"\n  {feat}:")
            for name, ids in [('train', train_ids), ('val', val_ids), ('test', test_ids)]:
                st = summarize(segment_features, ids, feat)
                if feat == 'size_mean':
                    print(f"    {name:5s}: n={st['count']:4d}, mean={st['mean']:>10.2f} ± {st['std']:>8.2f}")
                else:
                    print(f"    {name:5s}: n={st['count']:4d}, mean={st['mean']:>10.4f} ± {st['std']:>8.4f}")
        print("=" * 60)
        print(f"✓ 报告已保存: {rpt_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Trace 数据拆分与二维分层采样脚本')
    parser.add_argument('--input', type=str, default='prxy_0.csv')
    parser.add_argument('--output_dir', type=str, default='../../Dataset/data_trace_segments/segments')
    parser.add_argument('--segment_size', type=int, default=2500)
    parser.add_argument('--prefix', type=str, default='seg')
    parser.add_argument('--train_ratio', type=float, default=0.8)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--test_ratio', type=float, default=0.1)
    parser.add_argument('--data_ratio', type=float, default=1.0, help='全局分层采样比例 (0~1)')
    parser.add_argument('--random_seed', type=int, default=42)
    parser.add_argument('--stratify', type=int, default=1, choices=[0,1])
    parser.add_argument('--n_bins', type=int, default=5, help='write_ratio 与 size 的分箱数')
    parser.add_argument('--min_group_size', type=int, default=3)
    parser.add_argument('--save_distribution_report', type=int, default=1, choices=[0,1])

    args = parser.parse_args()
    if not 0.0 < args.data_ratio <= 1.0: raise ValueError("--data_ratio 必须在 (0.0, 1.0] 范围内")
    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-6: raise ValueError("划分比例之和必须为 1.0")

    split_trace(**vars(args))
