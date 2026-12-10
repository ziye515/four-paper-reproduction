"""Score the frozen LLGAN study and its development controls."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from llgan_150 import (CASES, HERE, PREFIX, KernelPanel, cache_hits, decode, load_artifact,
                       partitions, profile, read_trace, save, source_data)


def digest(rows):
    return hashlib.sha256(rows.astype("<f8").tobytes()).hexdigest()


def cache(rows, fields, sector):
    positive = rows[:, fields.index("size")] > 0
    return cache_hits(rows[positive], fields, 262144, 4096, sector, False)["request_hit_rate"]


def real(case, root):
    prefix, fields, _, long, common = source_data(case)
    sector = 512 if CASES[case][0] == "spc" else 1
    records = {}
    for name, x, cols in (("prefix", prefix, fields), ("full", long, common),
                          ("suffix", long[600000:], common)):
        records[name] = profile(x, cols)
        records[name]["cache"] = cache(x, cols, sector)
    path = (HERE / CASES[case][1]).resolve()
    with path.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    save(root / case / "real.json", dict(input=str(path), sha256=fingerprint,
        prefix_sha256=digest(prefix), address_unit_bytes=sector, fields=fields, **records))


def locality(rows, fields, sector):
    clock, address, size = (fields.index(k) for k in ("timestamp", "offset", "size"))
    unit = next(fields.index(k) for k in ("unit", "lun", "volume") if k in fields)
    ordered = rows[np.argsort(rows[:, clock], kind="stable")]
    jumps, gaps, contiguous = [], [], []
    for code in np.unique(ordered[:, unit]):
        group = ordered[ordered[:, unit] == code]
        delta = np.diff(group[:, address]) * sector
        starts = group[:, address].astype(np.int64) * sector // 4096
        _, inverse = np.unique(starts, return_inverse=True)
        last = np.full(inverse.max() + 1, -1, dtype=np.int64)
        for index, address_id in enumerate(inverse):
            if last[address_id] >= 0:
                gaps.append(index - last[address_id])
            last[address_id] = index
        jumps.extend(np.abs(delta))
        contiguous.extend(delta == group[:-1, size])
    def quantiles(values):
        return np.quantile(values, [.5, .9, .99]).tolist() if len(values) else None
    return dict(address_jump_bytes_p50_p90_p99=quantiles(jumps),
                sequential_fraction=float(np.mean(contiguous)) if contiguous else None,
                same_start_block_reuse_intervals_p50_p90_p99=quantiles(gaps))


def development(case, run, output):
    schema, src, _ = CASES[case]
    prefix, fields, ids = read_trace(HERE / src, schema, PREFIX)
    train_idx, valid_idx = partitions()
    fitted, held = prefix[train_idx], prefix[valid_idx]
    sector = 512 if schema == "spc" else 1
    op = fields.index("opcode")
    panel = KernelPanel(fitted, held, op)
    blocks = held.reshape(-1, 60, held.shape[1])
    subsets = [blocks[i::5].reshape(-1, held.shape[1]) for i in range(5)]
    addresses = locality(held, fields, sector)
    def metrics(x):
        return [panel.score(x)["mmd"], float(x[:, op].mean()), cache(x, fields, sector)]
    observed = np.array([metrics(x) for x in subsets])
    reference = np.array([panel.score(held)["real_real_mmd"], held[:, op].mean(), cache(held, fields, sector)])
    scales = np.maximum(observed.std(axis=0, ddof=1), [0.005, 1/len(held), 1/len(held)])
    if run:
        rows, _ = load_artifact(run, fields, ids, digest(prefix))
        rows = rows[:len(held)]
    else:
        rows = np.random.default_rng(1729).normal(size=held.shape)
    result = dict(reference=reference.tolist(), scales=scales.tolist(), real_locality=addresses, variants={})
    for key, x in (("native", rows), ("conditional", decode(rows, fitted, fields))):
        if key == "native" and not run:
            continue
        values = np.array(metrics(x))
        result["variants"][key] = dict(mmd=panel.score(x), write_fraction=values[1],
            cache=values[2], score=float(np.max(np.abs(values-reference)/scales)),
            locality=locality(x, fields, sector))
    save(output, result)


def confirmation(case, run, output, decoder):
    prefix, fields, ids, long, common = source_data(case)
    i, v = partitions()
    fitted, held = prefix[i], prefix[v]
    generated, meta = load_artifact(run, fields, ids, digest(prefix))
    if decoder == "conditional" and meta.get("decoder") == "conditional":
        raise ValueError("trace is already decoded; omit --decoder conditional")
    sector = 512 if CASES[case][0] == "spc" else 1
    common_cols = [fields.index(k) for k in common]
    net = KernelPanel(fitted, held, fields.index("opcode"))
    clock = common.index("timestamp")
    spatial = [i for i in range(len(common)) if i != clock]
    future = long[600000:]
    tail = KernelPanel(fitted[:, common_cols], future, common.index("opcode"))
    tail_spatial = KernelPanel(fitted[:, common_cols][:, spatial], future[:, spatial],
                               spatial.index(common.index("opcode")))
    fixed = generated if decoder == "native" else decode(generated, fitted, fields)
    if len(fixed) != len(long):
        raise ValueError("expected a full-length generated trace")
    order = np.argsort(fixed[:, fields.index("timestamp")], kind="stable")
    sorted_rows = fixed[order][:, common_cols]
    observed = sorted_rows[600000:]
    if decoder == "conditional":
        artifact = output.parent / "decoded"
        artifact.mkdir(exist_ok=False)
        np.savez_compressed(artifact / "trace.npz", generated=fixed, fields=fields, id_values=ids)
        save(artifact / "result.json", meta | {"decoder": decoder})
        replay_path = artifact
    else:
        replay_path = run
    save(output, dict(config=meta["config"], replay_path=str(replay_path), decoder=decoder,
        prefix=net.score(fixed), native_prefix=net.score(generated), generated_prefix=profile(fixed[:PREFIX], fields),
        full=profile(fixed, fields), cache=cache(fixed, fields, sector),
        future=tail.score(observed), future_without_clock=tail_spatial.score(observed[:, spatial]),
        locality=locality(sorted_rows, common, sector), train_seconds=meta.get("train_seconds"),
        generation_seconds=meta.get("generation_seconds"), tail_epochs=meta.get("history", [])[-20:]))


def ranking(case, run, output):
    schema, src, _ = CASES[case]
    prefix, fields, ids = read_trace(HERE / src, schema, PREFIX)
    i, v = partitions()
    generated, meta = load_artifact(run, fields, ids, digest(prefix))
    panel = KernelPanel(prefix[i], prefix[v], fields.index("opcode"))
    save(output, dict(prefix=panel.score(generated), config=meta["config"],
                      tail_epochs=meta["history"][-20:], train_seconds=meta["train_seconds"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("real", "development", "confirmation", "ranking"))
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--decoder", choices=("native", "conditional"), default="native")
    args = parser.parse_args()
    if args.stage == "real":
        real(args.case, args.out)
    elif args.stage == "development":
        development(args.case, args.run, args.out)
    elif args.stage == "ranking":
        ranking(args.case, args.run, args.out)
    else:
        confirmation(args.case, args.run, args.out, args.decoder)
