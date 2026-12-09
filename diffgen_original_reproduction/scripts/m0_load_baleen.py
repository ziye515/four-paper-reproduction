"""M0: Parse Baleen trace, extract first 10k records, profile fields."""
import sys, csv, collections, statistics
import numpy as np

SRC = sys.argv[1] if len(sys.argv) > 1 else r"F:\trace模拟\data\baleen_raw\full_0.1_0.1.trace"
OUT = sys.argv[2] if len(sys.argv) > 2 else r"F:\trace模拟\data\baleen_first10k.csv"
REPORT = sys.argv[3] if len(sys.argv) > 3 else r"F:\trace模拟\diffgen_repro\results\m0_stats.txt"
N = 10000

rows = []
with open(SRC, encoding="utf-8") as f:
    for line in f:
        if line.startswith("#"):
            continue
        p = line.split()
        if len(p) >= 5:
            rows.append(p)
        if len(rows) >= N:
            break

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["op_time", "block_id", "io_size", "op_name"])
    for r in rows:
        w.writerow([r[3], r[0], r[2], r[4]])

lines = []
def log(s=""):
    lines.append(s); print(s)

log(f"source: {SRC}")
log(f"records extracted: {len(rows)} -> {OUT}")
log()
for idx, name in [(3, "op_time"), (0, "block_id"), (2, "io_size"), (4, "op_name")]:
    vals = [r[idx] for r in rows]
    uniq = collections.Counter(vals)
    log(f"--- {name} ---")
    log(f"  unique: {len(uniq)}  ratio: {len(uniq)/len(vals):.6f}")
    if name in ("op_time", "io_size", "block_id"):
        x = np.array([float(v) for v in vals])
        qs = np.percentile(x, [0, 5, 25, 50, 75, 95, 100])
        log(f"  min/5/25/50/75/95/max: " + ", ".join(f"{q:.4g}" for q in qs))
        log(f"  mean={x.mean():.4g} std={x.std():.4g}")
    if name == "op_name":
        log(f"  distribution: {dict(uniq.most_common())}")
    log()

# io_size as log2
sz = np.array([float(r[2]) for r in rows])
log("--- io_size log2 profile ---")
lg = np.log2(np.maximum(sz, 1))
uniq_lg = np.unique(np.round(lg, 6))
log(f"  distinct log2 values: {len(uniq_lg)}")
log(f"  log2 range: {lg.min():.3f} .. {lg.max():.3f}")
cnt = collections.Counter(np.round(lg, 3))
log("  top log2 sizes: " + str(cnt.most_common(12)))

open(REPORT, "w", encoding="utf-8").write("\n".join(lines))
