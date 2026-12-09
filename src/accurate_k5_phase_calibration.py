"""Decode K5 volume-zero traces with development-only chronological profiles."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.special import expit, logit

from accurate import source_indices, split_trace
from accurate_calibrate import interpolate_offsets, link_sector_runs, remap
from accurate_evaluate import request_stats
from accurate_trace import read_trace


def calibrate_phase(block, fitted, indices, fields, target_write, *, rng, address_rng=None):
    time, op, offset, size = (fields.index(k) for k in ("timestamp", "opcode", "offset", "size"))
    writes = np.flatnonzero(block[:, op] == 1)
    change = round(target_write * len(block)) - len(writes)
    if change:
        candidates = np.flatnonzero(block[:, op] == (change < 0))
        block[rng.choice(candidates, abs(change), replace=False), op] = int(change > 0)
    fitted_gaps = np.diff(fitted[:, time])
    adjacent = np.diff(indices) == 1
    if not adjacent.any() or np.any(fitted_gaps[adjacent] < 0):
        raise ValueError("phase requires chronologically adjacent training requests")
    gaps = np.diff(block[:, time])
    for code in (0, 1):
        source = fitted[fitted[:, op] == code]
        target = np.flatnonzero(block[:, op] == code)
        if not len(source) or not len(target):
            continue
        remap(block[:, size], target, source[:, size])
        if address_rng is None:
            remap(block[:, offset], target, source[:, offset])
        else:
            interpolate_offsets(block[:, offset], target, source[:, offset], address_rng)
        conditioned = fitted_gaps[adjacent & (fitted[1:, op] == code)]
        remap(gaps, np.flatnonzero(block[1:, op] == code), conditioned if len(conditioned) else fitted_gaps[adjacent])
    return gaps


def save(directory, data, fields, volumes, meta, protocol):
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(directory / "trace.npz", generated=data, fields=fields, id_values=volumes,
                        timestamp_order=np.arange(len(data)))
    result = {**meta, "phase_calibration": protocol, "generated": request_stats(data, fields)}
    (directory / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    meta = json.loads((args.run / "result.json").read_text(encoding="utf-8"))
    cfg = SimpleNamespace(**meta["config"])
    source, fields, volumes = read_trace(args.fit, "k5", cfg.records)
    if cfg.schema != "k5" or len(volumes) != 1:
        raise ValueError("this calibration expects a single K5 volume")
    digest = hashlib.sha256(source.astype("<f8").tobytes()).hexdigest()
    if digest != meta["input_prefix_f64le_sha256"]:
        raise ValueError("fitted source differs from the model input")
    layout = json.loads(args.manifest.read_text(encoding="utf-8"))
    phase_count, partial = divmod(layout["development_end_record"], args.phase_rows)
    if partial or phase_count < 3:
        raise ValueError("development interval must contain at least three complete phases")
    source_ids = source_indices(cfg.records, args.manifest)
    fitted, _ = split_trace(source, cfg)
    indices, _ = split_trace(source_ids, cfg)
    indices = indices[:, 0]
    partitions = [indices // args.phase_rows == phase for phase in range(phase_count)]
    if any(not mask.any() for mask in partitions):
        raise ValueError("each phase must contain a fitted sample")
    time, op = fields.index("timestamp"), fields.index("opcode")
    write_rates = np.array([fitted[mask, op].mean() for mask in partitions])
    trend = np.polyfit(np.arange(phase_count - 3, phase_count), logit(write_rates[-3:].clip(.01, .99)), 1)
    with np.load(args.run / "trace.npz", allow_pickle=False) as artifact:
        if tuple(artifact["fields"]) != fields or list(artifact["id_values"]) != volumes:
            raise ValueError("generated fields or volume do not match the fit")
        raw = artifact["generated"]
    if raw.shape[0] <= layout["development_end_record"]:
        raise ValueError("generated trace must extend beyond the development interval")
    raw = raw[np.argsort(raw[:, time], kind="stable")]
    calibrated = raw.copy()
    calibrated[:, op] = np.rint(calibrated[:, op])
    rng = np.random.default_rng(args.seed)
    address_rng = np.random.default_rng(args.seed) if args.interpolate_offsets else None
    rates, profiles = [], []
    clock = 0.
    for phase, start in enumerate(range(0, len(raw), args.phase_rows)):
        stop = min(start + args.phase_rows, len(raw))
        mask = partitions[min(phase, phase_count - 1)]
        write_rate = write_rates[phase] if phase < phase_count else float(expit(np.polyval(trend, phase)))
        block = calibrated[start:stop]
        gaps = calibrate_phase(block, fitted[mask], indices[mask], fields, write_rate,
                               rng=rng, address_rng=address_rng)
        block[:, time] = clock + np.r_[0., np.cumsum(gaps)]
        clock = block[-1, time] + float(np.median(gaps))
        rates.append(float(write_rate))
        profiles.append(mask)

    meta["config"] = {**meta["config"], "input": str(args.fit), "sampling_manifest": str(args.manifest)}
    meta.pop("final_mmd2_linear", None)
    protocol = {"source_run": str(args.run), "phase_rows": args.phase_rows, "seed": args.seed,
                "development_end_record": layout["development_end_record"],
                "interpolate_offsets": args.interpolate_offsets,
                "write_rate_target_by_phase": rates, "fitted_rows_by_phase": [int(mask.sum()) for mask in partitions],
                "future_profile": "Use the final development phase for gaps, addresses, lengths and sector transitions. "
                                  "Extrapolate log-odds of writes from the final three development phases."}
    save(args.output / "phase", calibrated, fields, volumes, meta, protocol)
    linked = calibrated.copy()
    sector_rates = []
    for phase, mask in enumerate(profiles):
        start = phase * args.phase_rows
        block = linked[start:start + args.phase_rows]
        sector_rates.append(link_sector_runs(block, np.arange(len(block)), fitted[mask], fields,
                                            rng, "markov", training_indices=indices[mask]))
    other = [i for i, name in enumerate(fields) if name != "offset"]
    if not np.array_equal(calibrated[:, other], linked[:, other]):
        raise ValueError("sector decoder changed a non-address field")
    save(args.output / "phase-sector", linked, fields, volumes, meta,
         {**protocol, "same_op_sector_run_transition_rates": sector_rates})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "manifest", "run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--phase-rows", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--interpolate-offsets", action="store_true",
                        help="Interpolate fitted address quantiles while preserving source alignment.")
    args = parser.parse_args()
    if args.phase_rows < 2:
        parser.error("a phase must contain at least two rows")
    run(args)
