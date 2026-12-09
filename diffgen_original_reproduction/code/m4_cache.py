"""M4 / Fig.6 + Table 3: cache simulation with real vs generated traces.

Compares the six policies on hit-ratio and average-latency curves for a
set of generation methods, then scores curve fidelity (ED/MSE/MAE/MMD).

Latency model: hits cost SSD latency, misses cost HDD latency, so
    avg_latency = hr * L_ssd + (1 - hr) * L_hdd
which is exactly the weighted average the paper describes.
"""
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_baleen, default_csv, results_path
from cache_sim import POLICIES, simulate

N = 10000
L_SSD_US = 100.0        # 100 us, typical NVMe read
L_HDD_US = 5000.0       # 5 ms, typical 7200rpm seek+transfer
CAP_FRACS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]


def load_gen(path):
    a = np.load(path)
    return {"op_time": a[:, 0], "block_id": a[:, 1],
            "io_size": a[:, 2], "op_name": a[:, 3]}


def hr_latency_curves(keys, caps):
    out = {}
    for name, cls in POLICIES.items():
        hr, lat = [], []
        for c in caps:
            s = cls(c)
            s.run(keys)
            hr.append(s.hit_ratio)
            lat.append(s.hit_ratio * L_SSD_US + (1 - s.hit_ratio) * L_HDD_US)
        out[name] = {"hr": hr, "lat": lat}
    return out


def curve_metrics(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return {
        "MSE": float(np.mean((a - b) ** 2)),
        "MAE": float(np.mean(np.abs(a - b))),
        "ED": float(np.sqrt(np.sum((a - b) ** 2))),
        "max_abs": float(np.max(np.abs(a - b))),
    }


def main():
    raw = load_baleen(default_csv())
    keys_real = raw["block_id"][:N].astype(int)
    footprint = len(np.unique(keys_real))
    caps = sorted({max(2, int(round(footprint * f))) for f in CAP_FRACS})
    print(f"footprint={footprint} capacities={caps}")

    real = hr_latency_curves(keys_real, caps)

    methods = {}
    for tag, fname in [("DiffGen-TrackA", "gen_trackA.npy"),
                       ("DiffGen-TrackB", "gen_trackB.npy")]:
        p = results_path(fname)
        if os.path.exists(p):
            methods[tag] = load_gen(p)
    # a naive i.i.d. baseline: shuffle the real block ids
    rng = np.random.default_rng(0)
    methods["Shuffled(real ids)"] = {
        "block_id": rng.permutation(keys_real)}

    report = {"capacities": caps, "footprint": footprint,
              "latency_us": {"ssd": L_SSD_US, "hdd": L_HDD_US},
              "real": real, "methods": {}}

    for tag, gen in methods.items():
        k = gen["block_id"].astype(int)
        # generated ids may be huge / negative -> remap densely
        _, k = np.unique(k, return_inverse=True)
        cur = hr_latency_curves(k, caps)
        per_policy = {}
        for pol in POLICIES:
            per_policy[pol] = {
                "hr": cur[pol]["hr"], "lat": cur[pol]["lat"],
                "hr_metrics": curve_metrics(real[pol]["hr"], cur[pol]["hr"]),
                "lat_metrics": curve_metrics(real[pol]["lat"], cur[pol]["lat"]),
            }
        report["methods"][tag] = per_policy
        mses = [v["hr_metrics"]["MSE"] for v in per_policy.values()]
        mae = [v["hr_metrics"]["MAE"] for v in per_policy.values()]
        print(f"\n{tag}: mean HR MSE={np.mean(mses):.5f} "
              f"mean HR MAE={np.mean(mae):.5f}")
        for pol in POLICIES:
            v = per_policy[pol]
            print(f"   {pol:8s} hr_real={real[pol]['hr'][0]:.3f}..{real[pol]['hr'][-1]:.3f} "
                  f"hr_gen={v['hr'][0]:.3f}..{v['hr'][-1]:.3f} "
                  f"MSE={v['hr_metrics']['MSE']:.5f}")

    with open(results_path("fig6_cache.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print("\nwritten fig6_cache.json")


if __name__ == "__main__":
    main()
