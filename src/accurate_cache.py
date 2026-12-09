"""Compare real and generated traces using a common block LRU cache."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path

import numpy as np

from accurate_trace import read_trace


def append_time_blocks(trace, fields, records_per_block):
    """Give independent generated blocks disjoint time spans before sorting."""
    trace = trace.copy()
    column = fields.index("timestamp")
    origin = 0.0
    for start in range(0, len(trace), records_per_block):
        clock = trace[start:start + records_per_block, column]
        clock -= clock.min()
        clock += origin
        origin = np.nextafter(clock.max(), np.inf)
    return trace


def generated_window(trace, fields, records, *, start=None, block_records=0):
    if start is None:
        return append_time_blocks(trace[:records], fields, block_records) if block_records else trace[:records]
    prefix = trace[:start + records]
    if block_records:
        prefix = append_time_blocks(prefix, fields, block_records)
    order = np.argsort(prefix[:, fields.index("timestamp")], kind="stable")
    return prefix[order[start:]]


def cache_hits(trace, fields, capacity_blocks, block_bytes, address_unit, merge_units, reset_records=0):
    columns = {name: i for i, name in enumerate(fields)}
    trace = trace[np.argsort(trace[:, columns["timestamp"]], kind="stable")]
    offsets = np.rint(trace[:, columns["offset"]]).astype(np.int64) * address_unit
    sizes = np.rint(trace[:, columns["size"]]).astype(np.int64)
    identifier = next((name for name in ("unit", "lun", "volume") if name in columns), None)
    units = np.zeros(len(trace), dtype=np.int64) if merge_units or identifier is None else (
        trace[:, columns[identifier]].astype(np.int64))
    if np.any(offsets < 0) or np.any(sizes <= 0):
        raise ValueError("expected positive request sizes and nonnegative offsets")
    cache = OrderedDict()
    request_hits = block_hits = touched = 0
    for index, (unit, offset, size) in enumerate(zip(units.tolist(), offsets.tolist(), sizes.tolist())):
        if reset_records and index and index % reset_records == 0:
            cache.clear()
        touched_blocks = [(unit, block) for block in range(offset // block_bytes,
                                                           (offset + size - 1) // block_bytes + 1)]
        hits = sum(block in cache for block in touched_blocks)
        request_hits += hits == len(touched_blocks)
        block_hits += hits
        touched += len(touched_blocks)
        for block in touched_blocks:
            if block in cache:
                cache.move_to_end(block)
            else:
                cache[block] = None
                if len(cache) > capacity_blocks:
                    cache.popitem(last=False)
    return {"requests": len(trace), "request_hits": request_hits, "request_hit_rate": request_hits / len(trace),
            "blocks_touched": touched, "block_hits": block_hits, "block_hit_rate": block_hits / touched}


def compare(args):
    real_records = args.real_records or args.records
    stop = args.real_start_record + real_records
    raw, raw_fields, _ = read_trace(args.input, args.schema, stop, omit_response=True)
    raw = raw[args.real_start_record:]
    zero_sized = raw[:, raw_fields.index("size")] == 0
    if args.drop_empty_real:
        raw = raw[~zero_sized]
    traces = {"real": (raw, raw_fields)}
    for item in args.run:
        name, path = item.split("=", 1)
        if name in traces:
            raise ValueError(f"duplicate method {name}")
        with np.load(Path(path) / "trace.npz", allow_pickle=False) as source:
            fields = source["fields"].tolist()
            output = generated_window(source["generated"], fields, args.records,
                                      start=args.generated_start_record, block_records=args.generated_block_records)
            if len(output) != args.records:
                raise ValueError(f"short trace for {name}")
            traces[name] = (output, fields)
    merge = any(not {"unit", "lun", "volume"}.intersection(fields) for _, fields in traces.values())
    reports = {}
    unit = 512 if args.schema == "spc" else 1
    for capacity_mib in args.capacity_mib:
        blocks = capacity_mib * 2**20 // args.block_bytes
        reports[capacity_mib] = {name: cache_hits(trace, fields, blocks, args.block_bytes, unit, merge,
                                                args.reset_cache_every)
                                 for name, (trace, fields) in traces.items()}
    result = {"protocol": "Cold block LRU with write allocation. Count request hits only if all blocks hit. "
                          "Replay each selected prefix in stable timestamp order. "
                          "For the block protocol, concatenate independent generated periods before sorting.",
              "real_records": len(raw),
              "zero_size_real_records_dropped": int(zero_sized.sum()) if args.drop_empty_real else 0,
              "generated_records_per_method": args.records,
              "generated_block_records": args.generated_block_records,
              "block_bytes": args.block_bytes, "input_address_unit_bytes": unit,
              "source_units_merged": merge, "source": str(args.input), "methods": args.run,
              "results_by_capacity_mib": reports}
    if args.real_start_record:
        result["real_record_interval_1based"] = [args.real_start_record + 1, stop]
    else:
        result["real_prefix_records"] = real_records
    if args.generated_start_record is not None:
        result["generated_record_interval_1based"] = [args.generated_start_record + 1,
                                                       args.generated_start_record + args.records]
        result["protocol"] += " Select the generated interval after sorting its candidate prefix."
    if args.reset_cache_every:
        result["cache_reset_every_records"] = args.reset_cache_every
        result["protocol"] += " Reset the cache at each fixed request boundary in every trace."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({c: {m: x["request_hit_rate"] for m, x in v.items()} for c, v in reports.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schema", choices=("spc", "systor", "k5"), required=True)
    parser.add_argument("--run", action="append", default=[], metavar="METHOD=RESULT_DIR",
                        help="Include a generated trace. Omit to measure the real trace only.")
    parser.add_argument("--records", type=int, default=60_000)
    parser.add_argument("--generated-block-records", type=int, default=0,
                        help="Concatenate generated periods before timestamp sorting, using this many events per period.")
    parser.add_argument("--reset-cache-every", type=int, default=0,
                        help="Restart the cache after this many requests on both real and generated traces.")
    parser.add_argument("--real-records", type=int, help="Override the number of real input records")
    parser.add_argument("--real-start-record", type=int, default=0,
                        help="Number of initial real records to skip before starting a cold cache replay.")
    parser.add_argument("--generated-start-record", type=int,
                        help="Skip this many generated requests in stable timestamp order within the candidate prefix.")
    parser.add_argument("--drop-empty-real", action="store_true", help="Skip zero-size source events")
    parser.add_argument("--block-bytes", type=int, default=4096)
    parser.add_argument("--capacity-mib", type=int, nargs="+", default=(2, 16, 64))
    args = parser.parse_args()
    if (args.records <= 0 or args.real_records is not None and args.real_records <= 0
            or min(args.generated_block_records, args.real_start_record, args.reset_cache_every) < 0
            or (args.generated_start_record is not None and args.generated_start_record < 0)
            or args.block_bytes <= 0 or min(args.capacity_mib) * 2**20 < args.block_bytes):
        parser.error("records, block size and cache capacity must be positive")
    compare(args)
