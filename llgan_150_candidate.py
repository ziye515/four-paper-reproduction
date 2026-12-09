"""Test a common CPU LLGAN configuration and train-only decoding controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import time

import numpy as np

from llgan_150 import (CASES, METHODS, KernelPanel, cache_hits, decode, load_artifact,
                       partitions, profile, save, source_data, train_command)


def train_case(args, name, method="LLGAN", kernel_weight=0):
    from types import SimpleNamespace
    dest = args.out / name / ("cpu100" if method == "LLGAN" else "cpu100-" + method)
    if kernel_weight:
        dest = args.out / name / "cpu100-kernel"
    cmd = train_command(SimpleNamespace(case=name), .001, dest)
    for option, value in (("--epochs", 100), ("--generate", CASES[name][2]), ("--threads", 1)):
        cmd[cmd.index(option) + 1] = str(value)
    cmd.extend(["--method", method])
    if kernel_weight:
        cmd.extend(["--kernel-weight", str(kernel_weight)])
    if method not in ("LLGAN", "WLLGAN"):
        cmd.remove("--discriminator-feedback")
    with dest.with_suffix(".stdout").open("w") as out, dest.with_suffix(".stderr").open("w") as err:
        subprocess.run(cmd, stdout=out, stderr=err, check=True, timeout=2400)


def kernel_case(args, name):
    train_case(args, name, kernel_weight=10)
    prefix, fields, ids, _, common = source_data(name)
    idx, valid = partitions()
    panel = KernelPanel(prefix[idx], prefix[valid], fields.index("opcode"))
    fp = hashlib.sha256(prefix.astype("<f8").tobytes()).hexdigest()
    dest = args.out / name
    gen, meta = load_artifact(dest / "cpu100-kernel", fields, ids, fp)
    select = [fields.index(k) for k in common]
    measurement = dict(prefix=panel.score(gen), full=profile(gen[:, select], common),
                       cache=cache_hits(gen, fields, 262144, 4096, 512 if CASES[name][0]=="spc" else 1,
                                        False)["request_hit_rate"], train_seconds=meta["train_seconds"])
    save(dest / "kernel.json", measurement)


def baselines_case(args, name):
    from llgan_150 import read_trace, HERE, PREFIX
    schema, src, _ = CASES[name]
    p, fields, ids = read_trace(HERE / src, schema, PREFIX)
    fitted, valid = partitions()
    panel = KernelPanel(p[fitted], p[valid], fields.index("opcode"))
    fp = hashlib.sha256(p.astype("<f8").tobytes()).hexdigest()
    result = {}
    for method in METHODS:
        if method != "LLGAN":
            train_case(args, name, method)
        dest = args.out / name / ("cpu100" if method == "LLGAN" else "cpu100-" + method)
        generated, meta = load_artifact(dest, fields, ids, fp)
        result[method] = dict(raw=panel.score(generated),
                              calibrated=panel.score(decode(generated, p[fitted], fields)),
                              train_seconds=meta["train_seconds"], config=meta["config"])
        save(args.out / name / "cpu100-architecture.json", result)


def smooth_addresses(decoded, raw, train, fields, sector, seed):
    """Retain repeated training addresses; spread singletons inside their observed neighborhood."""
    out = decoded.copy()
    addr, op, t = (fields.index(k) for k in ("offset", "opcode", "timestamp"))
    unit = next(fields.index(k) for k in ("unit", "lun", "volume") if k in fields)
    edges = np.unique(np.quantile(train[:, t], [.25, .5, .75]))
    groups, refs = np.searchsorted(edges, out[:, t]), np.searchsorted(edges, train[:, t])
    rng = np.random.default_rng(seed)
    for phase, code, wr in np.unique(np.column_stack((groups, out[:, unit], out[:, op])), axis=0):
        idx = np.flatnonzero((groups == phase) & (out[:, unit] == code) & (out[:, op] == wr))
        support = train[(refs == phase) & (train[:, unit] == code) & (train[:, op] == wr), addr]
        if len(support) < 2:
            continue
        grid, counts = np.unique((support / sector).astype(np.int64), return_counts=True)
        if len(grid) < 2:
            continue
        order = idx[np.lexsort((rng.random(len(idx)), raw[idx, addr]))]
        chosen = np.searchsorted(counts.cumsum(), np.arange(len(idx)) * len(support) // len(idx), side="right")
        starts = np.r_[grid[0], (grid[:-1] + grid[1:]) // 2 + 1]
        ends = np.r_[starts[1:], grid[-1] + 1]
        sampled = grid[chosen].copy()
        cold = counts[chosen] == 1
        sampled[cold] = rng.integers(starts[chosen[cold]], ends[chosen[cold]])
        out[order, addr] = sampled * sector
    return out


def coverage_case(args, name):
    """Isolate calibration-data coverage with identical noise and disjoint future evaluation."""
    _, _, _, source, fields = source_data(name)
    idx, _ = partitions()
    rng = np.random.default_rng(1729)
    blocks = np.arange(600000).reshape(10, 1000, 60)
    chosen = np.concatenate([b[np.sort(rng.choice(1000, 100, replace=False))].ravel() for b in blocks])
    fitted = {"prefix": source[idx], "distributed": source[chosen[idx]]}
    tail = source[600000:]
    no_time = [i for i, k in enumerate(fields) if k != "timestamp"]
    panel = KernelPanel(fitted["prefix"][:, no_time], tail[:, no_time],
                        no_time.index(fields.index("opcode")))
    # No GAN weights or scores from the first fit can carry extra rows into the second arm.
    noise = rng.normal(size=(len(tail), len(fields)))
    sector_bytes = 512 if CASES[name][0] == "spc" else 1
    def score(x):
        positive = x[:, fields.index("size")] > 0
        return dict(mmd_without_time=panel.score(x[:, no_time]), profile=profile(x, fields),
                    cache=cache_hits(x[positive], fields, 262144, 4096, sector_bytes, False)["request_hit_rate"])
    result = {"tail_start": 600001, "tail_records": len(tail), "real": score(tail)}
    for mode, train in fitted.items():
        x = decode(noise, train, fields)
        x = smooth_addresses(x, noise, train, fields, 512 // sector_bytes, 1729)
        result[mode] = score(x)
        result[mode]["train"] = profile(train, fields)
    save(args.out / name / "coverage.json", result)


def cache_limit_case(args, name):
    """Measure the largest possible cold request hit rate over all block LRU capacities."""
    _, _, _, full, fields = source_data(name)
    size_col = fields.index("size")
    full = full[full[:, size_col] > 0]
    # Even an unaligned request touches at most ceil(size / block) + 1 blocks.
    capacity = int(np.sum(np.ceil(full[:, size_col] / 4096) + 1))
    stats = cache_hits(full, fields, capacity, 4096, 512 if CASES[name][0] == "spc" else 1, False)
    save(args.out / name / "cache-ceiling.json", dict(block_bytes=4096, capacity_blocks=capacity,
                                                       never_evicts=True, **stats))


def evaluate_case(args, name):
    prefix, fields, ids, full, common = source_data(name)
    idx, valid = partitions()
    train = prefix[idx]
    dest = args.out / name
    fp = hashlib.sha256(prefix.astype("<f8").tobytes()).hexdigest()
    kernel = KernelPanel(train, prefix[valid], fields.index("opcode"))
    common_cols = [fields.index(k) for k in common]
    common_kernel = KernelPanel(train[:, common_cols], prefix[valid][:, common_cols], common.index("opcode"))
    spatial = [fields.index(k) for k in common if k != "timestamp"]
    actual_spatial = [common.index(k) for k in common if k != "timestamp"]
    no_clock = KernelPanel(train[:, spatial], full[600000:, actual_spatial], spatial.index(fields.index("opcode")))
    raw, meta = load_artifact(dest / "cpu100", fields, ids, fp)
    decoded = decode(raw, train, fields)
    adjusted = smooth_addresses(decoded, raw, train, fields, 1 if CASES[name][0] == "spc" else 512, 1729)
    def measure(x):
        col = [fields.index(k) for k in common]
        projected = x[:, col]
        tail = np.argsort(projected[:, common.index("timestamp")], kind="stable")[600000:]
        return dict(prefix=kernel.score(x), suffix_without_time=no_clock.score(x[tail][:, spatial]),
                    full=profile(projected, common), cache=cache_hits(projected, common, 262144, 4096,
                    512 if CASES[name][0] == "spc" else 1, False)["request_hit_rate"])
    result = {key: measure(x) for key, x in (("raw", raw), ("conditional", decoded), ("smoothed", adjusted))}
    # Equal-length negative controls isolate the contribution of architecture to prefix MMD.
    # Use the same training rows and validation draws for every control.
    ogan, _ = load_artifact(args.runs / "training" / (name + "-OGAN"), fields, ids, fp)
    take = min(len(ogan), len(raw), 60000)
    inputs = {"LLGAN": raw[:take], "OGAN": ogan[:take],
              "noise": np.random.default_rng(1729).normal(size=(take, len(fields)))}
    result["controls"] = {}
    for key, x in inputs.items():
        calibrated = decode(x, train, fields)
        result["controls"][key] = dict(input_rows=take, conditional_mmd=kernel.score(calibrated),
                                       common_mmd=common_kernel.score(calibrated[:, common_cols]))
    positive = prefix[:, fields.index("size")] > 0
    result["real_prefix_cache"] = cache_hits(prefix[positive], fields, 262144, 4096,
                    512 if CASES[name][0] == "spc" else 1, False)["request_hit_rate"]
    result["suffix_real_vs_train_without_time"] = no_clock.score(train[:, spatial])
    result["config"] = meta["config"]
    result["train_seconds"] = meta["train_seconds"]
    result["generate_seconds"] = meta["generation_seconds"]
    result["smoothed_address_changed_fraction"] = float(np.mean(adjusted[:, fields.index("offset")] != decoded[:, fields.index("offset")]))
    save(dest / "candidate.json", result)
    artifact = dest / "cpu100-smoothed"
    artifact.mkdir(exist_ok=False)
    np.savez_compressed(artifact / "trace.npz", generated=adjusted, fields=fields, id_values=ids)
    save(artifact / "result.json", dict(config=meta["config"], parent=str(dest / "cpu100"),
         decoder="four training time bins plus singleton-address interpolation"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--stage", choices=("train", "evaluate", "baselines", "coverage", "kernel", "cache-limit"), required=True)
    args = p.parse_args()
    started = time.monotonic()
    worker = {"train": train_case, "evaluate": evaluate_case, "baselines": baselines_case,
              "coverage": coverage_case, "kernel": kernel_case, "cache-limit": cache_limit_case}[args.stage]
    with ThreadPoolExecutor(max_workers=4 if args.stage in ("train", "baselines", "kernel") else 1) as pool:
        list(pool.map(lambda name: worker(args, name), CASES))
    save(args.out / ("candidate-" + args.stage + "-timing.json"), dict(seconds=time.monotonic()-started))
