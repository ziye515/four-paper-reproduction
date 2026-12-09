"""Plot the measured LLGAN comparator training histories for Fig. 3."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATASETS = (("Financial1", "Financial1 (OLTP)"), ("K5Cloud-v0", "K5Cloud volume 0"),
            ("Systor-LUN0", "Systor LUN0"), ("WebSearch1", "WebSearch1"))
METHODS = ("LLGAN", "OGAN", "LCGAN", "WLCGAN", "WLLGAN")
COLORS = ("#125398", "#bb4a23", "#05735b", "#8b4d99", "#ad750f")


def render(training, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    fig.subplots_adjust(left=.105, right=.98, top=.88, bottom=.16, hspace=.29, wspace=.16)
    fig.suptitle("LLGAN model comparison on the four local inputs", fontsize=15)
    for ax, (dataset, title) in zip(axes.flat, DATASETS):
        for method, color in zip(METHODS, COLORS):
            directory = training / f"{dataset}-{method}"
            result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
            history = result["history"]
            epochs = [point["epoch"] for point in history]
            if result["config"]["method"] != method or epochs != list(range(1, 101)):
                raise ValueError(f"expected a complete 100-epoch {method} history in {directory}")
            ax.plot(epochs, [point["mmd2_linear"] for point in history], color=color, label=method,
                    linewidth=1.6 if method == "LLGAN" else 1.0)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlim(1, 100)
        ax.axhline(0, color="#7c8792", linewidth=.6)
        ax.grid(True, alpha=.2)
    fig.supxlabel("Training epoch", y=.075)
    fig.supylabel("Holdout RBF MMD² (local linear estimator)", x=.02)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .012), ncols=5, frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.training, args.output)
