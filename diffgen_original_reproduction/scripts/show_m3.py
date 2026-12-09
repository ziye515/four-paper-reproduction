import json, os, glob
import numpy as np
base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
d = json.load(open(os.path.join(base, "fig5_end2end.json"), encoding="utf-8"))
for t in ("track_A", "track_B"):
    e = d[t]["evaluation"]
    print("===", t, "mean_MSE_row", round(e["mean_MSE_row"], 4),
          "mean_MMD", round(e["mean_MMD"], 4), "===")
    for f, v in e["fields"].items():
        print("  %-9s MSE_row=%.4f MSE_sorted=%.4f MMD=%.4f MAE=%.4f" %
              (f, v["MSE_row"], v["MSE_sorted"], v["MMD"], v["MAE_row"]))
    print("  integrity:", {k: round(x, 4) for k, x in e["integrity"].items()})
    print()
for t in ("A", "B"):
    p = os.path.join(base, "gen_track%s.npy" % t)
    if os.path.exists(p):
        a = np.load(p)
        print(t, "shape", a.shape, "io_size uniq", len(np.unique(a[:, 2])),
              "block_id uniq", len(np.unique(a[:, 1])),
              "io_size range", round(a[:, 2].min()), round(a[:, 2].max()))
