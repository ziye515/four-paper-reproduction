"""Measure same-count I/O replay on a disposable WSL file using direct I/O."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from accurate_trace import read_trace


def align_volume_codes(trace, fields, source_ids, canonical_ids):
    """Translate trace-local ordinal codes before folding into shared device addresses."""
    field = next((name for name in ("unit", "lun", "volume") if name in fields), None)
    if field is None:
        return trace
    canonical_codes = {value: index for index, value in enumerate(canonical_ids)}
    if not source_ids or len(source_ids) != len(set(source_ids)):
        raise ValueError("expected a unique original volume ID for each generated trace code")
    column = fields.index(field)
    values = trace[:, column]
    if not (np.isfinite(values).all() and (values == np.rint(values)).all()
            and (values >= 0).all() and (values < len(source_ids)).all()):
        raise ValueError("generated volume code is outside its ID table")
    codes = np.asarray([canonical_codes[value] for value in source_ids])
    aligned = trace.copy()
    aligned[:, column] = codes[values.astype(np.intp)]
    return aligned


def request_queue(trace, fields, sector_bytes, device_bytes, alignment, merge_units=False):
    idx = {field: i for i, field in enumerate(fields)}
    trace = trace[np.argsort(trace[:, idx["timestamp"]], kind="stable")]
    offset = np.rint(trace[:, idx["offset"]]).astype(np.uint64) * sector_bytes
    length = np.rint(trace[:, idx["size"]]).astype(np.uint64)
    writes = trace[:, idx["opcode"]]
    ident = next((name for name in ("unit", "lun", "volume") if name in fields), None)
    unit = (np.zeros(len(trace), dtype=np.uint64) if merge_units or ident is None
            else trace[:, idx[ident]].astype(np.uint64))
    if (not np.isclose(writes, np.rint(writes), atol=1e-6).all()
            or not np.isin(np.rint(writes), [0, 1]).all() or (length == 0).any()
            or not np.isfinite(trace).all() or (trace[:, idx["offset"]] < 0).any()):
        raise ValueError("non-finite or invalid trace fields")
    # Preserve local address gaps and distinguish units via a fixed aligned
    # translation; wrapping both methods to one file can alias distant ranges.
    offset = (offset + unit * ((device_bytes // alignment) // 3 * alignment)) % device_bytes
    length = (length + offset % alignment + alignment - 1) // alignment * alignment
    offset = offset // alignment * alignment
    offset = np.minimum(offset, device_bytes - length)
    if length.max() > min(4 * 1024**2, device_bytes):
        raise ValueError("request exceeds direct I/O worker limit")
    dtype = [("offset", "<u8"), ("length", "<u4"), ("write", "<u4")]
    requests = np.empty(len(trace), dtype=dtype)
    requests["offset"], requests["length"], requests["write"] = offset, length, np.rint(writes)
    return requests


def replay(args):
    result = json.loads((args.run / "result.json").read_text())
    cfg = result["config"]
    real, fields, real_ids = read_trace(args.input, cfg["schema"], args.records)
    with np.load(args.run / "trace.npz", allow_pickle=False) as data:
        fake = data["generated"]
        fake_fields = data["fields"].tolist()
        generated_ids = data["id_values"].tolist() if "id_values" in data else []
    if args.records > len(fake):
        raise ValueError("model output is shorter than requested replay")
    args.output.mkdir(parents=True, exist_ok=False)
    backend = args.output / "scratch"
    sector = 512 if cfg["schema"] == "spc" else 1
    capacity = args.file_mib * 2**20
    merged = not {"unit", "lun", "volume"}.intersection(fake_fields)
    if not merged and generated_ids:
        canonical_ids = list(dict.fromkeys(real_ids + generated_ids))
        fake = align_volume_codes(fake[:args.records], fake_fields, generated_ids, canonical_ids)
    queues = {"real": request_queue(real, fields, sector, capacity, args.alignment, merge_units=merged),
              "generated": request_queue(fake[:args.records], fake_fields, sector, capacity, args.alignment, merge_units=merged)}
    reports = {key: [] for key in queues}
    with tempfile.TemporaryDirectory(prefix="direct-", dir=args.output) as directory:
        temp = Path(directory)
        backend = temp / backend.name
        with backend.open("xb") as file:
            block = np.random.default_rng(1204).bytes(2**20)
            for _ in range(args.file_mib):
                file.write(block)
            file.flush()
            os.fsync(file.fileno())
        for key, queue in queues.items():
            queue.tofile(temp / key)
        for repetition in range(args.repetitions):
            keys = list(queues) if repetition % 2 == 0 else list(reversed(queues))
            for key in keys:
                latency_file = args.output / f"{repetition+1}-{key}-latency-ns.bin"
                argv = [str(args.executable.resolve()), str(backend), str(temp / key),
                        str(args.records), str(args.workers), str(latency_file)]
                cmd = subprocess.run(argv, capture_output=True, text=True, timeout=600)
                (args.output / f"{repetition+1}-{key}.log").write_text(cmd.stdout + cmd.stderr)
                cmd.check_returncode()
                summary = json.loads(cmd.stdout)
                latency_us = np.fromfile(latency_file, dtype="<u8") / 1000
                if summary["completed"] != args.records or len(latency_us) != args.records:
                    raise ValueError("short replay")
                elapsed = summary["elapsed_ns"] / 1e9
                reports[key].append(dict(summary, seconds=elapsed, iops=args.records / elapsed,
                                         latency_us_q50_q95_q99=np.quantile(latency_us, [.5,.95,.99]).tolist(),
                                         latency_bins=[float(mask.mean()) for mask in
                                                       (latency_us <= 10,
                                                        (latency_us > 10) & (latency_us <= 20),
                                                        (latency_us > 20) & (latency_us <= 30),
                                                        latency_us > 30)],
                                         write_fraction=float(queues[key]["write"].mean()),
                                         aligned_io_bytes=int(queues[key]["length"].sum())))
    real_iops, fake_iops = (float(np.median([r["iops"] for r in reports[key]])) for key in reports)
    real_time, fake_time = (float(np.median([r["seconds"] for r in reports[key]])) for key in reports)
    out = {"protocol": "WSL ext4 regular file O_DIRECT, saturated synchronous worker queue",
           "notes": "Operations, request counts and sizes from the trace are retained up to direct-I/O alignment. "
                    "Timestamps determine request order; inter-arrival delays are skipped. "
                    "Addresses are folded into a shared regular file; host cache effects are possible.",
           "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
           "paper_exact": False, "source_sector_bytes": sector, "source_units_merged": merged, "reports": reports,
           "iops_relative_error": abs(fake_iops - real_iops) / real_iops,
           "time_agreement_min_over_max": min(fake_time, real_time) / max(fake_time, real_time)}
    (args.output / "result.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: out[k] for k in ("iops_relative_error", "time_agreement_min_over_max")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "input", "output", "executable"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--records", type=int, default=60_000)
    p.add_argument("--file-mib", type=int, default=256)
    p.add_argument("--alignment", type=int, choices=(512, 4096), default=512)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--repetitions", type=int, default=3)
    args = p.parse_args()
    if not (0 < args.records <= 2_000_000 and 16 <= args.file_mib <= 4096
            and 1 <= args.workers <= 64 and args.repetitions > 0):
        p.error("invalid replay budget")
    replay(args)
