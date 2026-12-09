"""Generate the report figures from saved results."""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import results_path, load_baleen, default_csv, zscore

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "figs_out")
os.makedirs(OUT, exist_ok=True)

METHOD_COLORS = {
    "Distribution": "#d95f02", "Histogram": "#1b9e77",
    "Transformer": "#7570b3", "LSTM": "#e7298a", "RNN": "#66a61e",
}


def fig2():
    d = json.load(open(results_path("fig2.json"), encoding="utf-8"))
    fields = ["io_size", "op_time", "op_name"]
    methods = ["Distribution", "Histogram", "Transformer", "LSTM", "RNN"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(fields))
    w = 0.16
    for i, m in enumerate(methods):
        vals = [d[f][m]["metrics"]["MSE_row"] for f in fields]
        axes[0].bar(x + i * w, vals, w, label=m, color=METHOD_COLORS[m])
        tg = [d[f][m]["gen_s"] for f in fields]
        axes[1].bar(x + i * w, tg, w, label=m, color=METHOD_COLORS[m])
    for ax, title, ylab in [(axes[0], "MSE (row-aligned, z-space)", "MSE"),
                            (axes[1], "Generation time", "seconds")]:
        ax.set_xticks(x + 2 * w)
        ax.set_xticklabels(fields)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.grid(axis="y", alpha=0.3)
    axes[1].set_yscale("log")
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle("Fig.2 reproduction: Baleen first 10k, 6 epochs", fontsize=12)
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_repro.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig4():
    d = json.load(open(results_path("fig4_classifier.json"), encoding="utf-8"))
    models = ["RF", "DT", "SVM", "KNN", "NB"]
    sets = ["clean", "uniform", "exponential"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(models))
    w = 0.26
    cols = {"clean": "#1b9e77", "uniform": "#d95f02",
            "exponential": "#7570b3"}
    for i, s in enumerate(sets):
        vals = [d["per_model"][m][s]["acc"] for m in models]
        ax.bar(x + i * w, vals, w, label=s, color=cols[s])
    ax.set_xticks(x + w)
    ax.set_xticklabels(models)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    ax.set_title("Fig.4 reproduction: 5 classifiers x 3 test sets")
    fig.tight_layout()
    p = os.path.join(OUT, "fig4_repro.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig6():
    d = json.load(open(results_path("fig6_cache.json"), encoding="utf-8"))
    caps = d["capacities"]
    policies = ["FIFO", "LRU", "LFU", "2Q", "LIRS", "TinyLFU"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, pol in zip(axes.ravel(), policies):
        ax.plot(caps, d["real"][pol]["hr"], "k-", lw=2, label="real")
        for m, ls in [("DiffGen-TrackB", "o-"), ("DiffGen-TrackA", "s-"),
                      ("Shuffled(real ids)", "^--")]:
            if m in d["methods"]:
                ax.plot(caps, d["methods"][m][pol]["hr"], ls, ms=4, label=m)
        ax.set_title(pol)
        ax.set_xlabel("cache capacity (objects)")
        ax.set_ylabel("hit ratio")
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 1)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Fig.6 reproduction: hit-ratio curves, Baleen")
    fig.tight_layout()
    p = os.path.join(OUT, "fig6_repro.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig8():
    d = json.load(open(results_path("fig8_length.json"), encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (field, data) in zip(axes, d["fields"].items()):
        for m, rows in data.items():
            ax.plot([r["L"] for r in rows], [r["MSE_row"] for r in rows],
                    "o-", label=m, color=METHOD_COLORS.get(m, "k"))
        ax.set_title(field)
        ax.set_xlabel("generation length")
        ax.set_ylabel("MSE (row-aligned)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Fig.8 reproduction: MSE vs generation length")
    fig.tight_layout()
    p = os.path.join(OUT, "fig8_repro.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig8_hr():
    d = json.load(open(results_path("fig8_length.json"), encoding="utf-8"))
    hr = d["hr_drift"]
    L = d["lengths"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(L, [hr["real"][str(k)] if isinstance(list(hr["real"].keys())[0], str)
                else hr["real"][k] for k in L], "k-o", lw=2, label="real")
    for m, rows in hr["generated"].items():
        ax.plot([r["L"] for r in rows], [r["hr"] for r in rows],
                "s--", label=m)
    ax.set_xlabel("generation length")
    ax.set_ylabel("LRU hit ratio")
    ax.set_title(f"Hit-ratio drift (capacity={hr['capacity']})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p = os.path.join(OUT, "fig8_hr_drift.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def io_size_dist():
    """Show why the histogram beats a continuous fit on block sizes."""
    raw = load_baleen(default_csv())
    x = raw["io_size"][:10000]
    from generators import gen_statistical, gen_histogram_markov
    d, _, _ = gen_statistical(x, n=10000)
    h, _ = gen_histogram_markov(x, n=10000)
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.logspace(np.log10(1e5), np.log10(2e7), 60)
    ax.hist(x, bins=bins, alpha=0.6, label="real", density=True)
    ax.hist(h, bins=bins, alpha=0.6, label="histogram", density=True)
    ax.hist(d, bins=bins, alpha=0.5, label="powerlaw fit", density=True)
    ax.set_xscale("log")
    ax.set_xlabel("io_size (bytes, log)")
    ax.set_ylabel("density")
    ax.set_title("io_size: block-aligned ladder vs continuous fit")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "io_size_dist.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


if __name__ == "__main__":
    for fn in (fig2, fig4, fig6, fig8, fig8_hr, io_size_dist):
        try:
            print("ok", fn())
        except Exception as e:
            print("FAIL", fn.__name__, type(e).__name__, e)
