# -*- coding: utf-8 -*-
"""Extract first N records from a Baleen (CMU PDL Baleen24) block-level trace.

Usage (run with isolated mode, data path passed as argv):
    PYTHONIOENCODING=utf-8 python -I extract_baleen.py <trace_file> <out_csv> [N]

Input format (space-separated, header line starts with '#'):
  Region1 (201910): block_id io_offset io_size op_time op_name pipeline user_namespace user_name
  Region4 (202110): block_id io_offset io_size op_time op_name user_namespace user_name host_name op_count

Output CSV columns (DiffGen paper naming):
  op_time, block_id, io_size, op_name  (op_name kept as the raw string)

Official op_name numeric mapping (from Baleen24 README):
  GET_TEMP=1, GET_PERM=2, PUT_TEMP=3, PUT_PERM=4,
  GET_NOT_INIT=5, PUT_NOT_INIT=6, UNKNOWN=100
  GET_OPS=[1,2,5], PUT_OPS=[3,4,6]
"""
import csv
import sys


def quantile(sorted_vals, q):
    """Linear-interpolation quantile on a sorted list."""
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def stats_line(name, vals):
    sv = sorted(vals)
    n = len(sv)
    return ("{name}: n={n} min={min} max={max} mean={mean:.6f} "
            "p5={p5} p25={p25} p50={p50} p75={p75} p95={p95}").format(
        name=name, n=n,
        min=repr(sv[0]), max=repr(sv[-1]),
        mean=sum(vals) / n,
        p5=repr(quantile(sv, 0.05)),
        p25=repr(quantile(sv, 0.25)),
        p50=repr(quantile(sv, 0.50)),
        p75=repr(quantile(sv, 0.75)),
        p95=repr(quantile(sv, 0.95)),
    )


def main():
    if len(sys.argv) < 3:
        print("usage: python -I extract_baleen.py <trace_file> <out_csv> [N]",
              file=sys.stderr)
        sys.exit(2)
    trace_file = sys.argv[1]
    out_csv = sys.argv[2]
    n_target = int(sys.argv[3]) if len(sys.argv) > 3 else 10000

    col_idx = {}
    rows = []
    total_lines = 0
    comment_lines = 0
    malformed = 0

    with open(trace_file, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n").rstrip("\r")
            if not line:
                continue
            if line.startswith("#"):
                comment_lines += 1
                # header line: "# block_id io_offset io_size op_time op_name ..."
                if not col_idx:
                    col_idx = {name: i for i, name in
                               enumerate(line.lstrip("#").split())}
                continue
            total_lines += 1
            if len(rows) >= n_target:
                continue
            parts = line.split()
            try:
                rec = {
                    "block_id": parts[col_idx["block_id"]],
                    "op_time": parts[col_idx["op_time"]],
                    "io_size": parts[col_idx["io_size"]],
                    "op_name": parts[col_idx["op_name"]],
                }
                # numeric sanity check on the fields we keep
                float(rec["op_time"])
                int(rec["block_id"])
                int(rec["io_size"])
                rows.append(rec)
            except (KeyError, IndexError, ValueError):
                malformed += 1

    if not col_idx:
        print("ERROR: no '# ...' header line found", file=sys.stderr)
        sys.exit(1)
    if not rows:
        print("ERROR: no records parsed", file=sys.stderr)
        sys.exit(1)

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["op_time", "block_id", "io_size", "op_name"])
        for r in rows:
            w.writerow([r["op_time"], r["block_id"], r["io_size"],
                        r["op_name"]])

    # ---- statistics ----
    print("input file        : %s" % trace_file)
    print("header columns    : %s" % ", ".join(
        k for k in sorted(col_idx, key=col_idx.get)))
    print("data lines in file: %d (comments: %d, malformed skipped: %d)"
          % (total_lines, comment_lines, malformed))
    print("records written   : %d -> %s" % (len(rows), out_csv))

    op_counts = {}
    for r in rows:
        op_counts[r["op_name"]] = op_counts.get(r["op_name"], 0) + 1
    print("\nop_name value counts (raw):")
    for k in sorted(op_counts, key=lambda x: (len(x), x)):
        print("  %-6s : %d  (%.2f%%)" % (k, op_counts[k],
                                         100.0 * op_counts[k] / len(rows)))

    uniq_blocks = len({r["block_id"] for r in rows})
    print("\nblock_id unique count: %d / %d  (ratio %.4f)"
          % (uniq_blocks, len(rows), uniq_blocks / float(len(rows))))

    print("\nio_size :")
    print("  " + stats_line("io_size", [int(r["io_size"]) for r in rows]))
    print("\nop_time :")
    print("  " + stats_line("op_time", [float(r["op_time"]) for r in rows]))


if __name__ == "__main__":
    main()
