"""Run the four GAN comparators in the Accurate paper across all inputs."""
import argparse
import os
from pathlib import Path
import tempfile

from run_matrix import dump_json, run


DATASETS = {
    "Financial1": ("../data/spc/Financial1.spc.bz2", "spc", 1_000_000),
    "WebSearch1": ("../data/spc/WebSearch1.spc.bz2", "spc", 1_000_000),
    "Systor": ("data/systor-official-single-file.csv.gz", "systor", 1_000_000),
    "K5Cloud": ("data/k5cloud-part001-volume0-full.csv.gz", "k5", 800_000),
}
METHODS = ("OGAN", "LCGAN", "WLCGAN", "WLLGAN")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--method", choices=METHODS, action="append")
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("expected a positive number of epochs")
    methods, datasets = args.method or METHODS, args.dataset or DATASETS
    cases = []
    for method in methods:
        for dataset in datasets:
            source, schema, count = DATASETS[dataset]
            cases.append({"name": f"{dataset}-{method}",
                          "arguments": ["--input", source, "--schema", schema, "--generate", str(count),
                                        "--method", method, "--batch", "50" if dataset == "K5Cloud" else "64"]})
    config = {"script": "accurate.py",
              "arguments": ["--epochs", str(args.epochs), "--device", args.device, "--records", "60000"],
              "cases": cases}
    with tempfile.TemporaryDirectory(prefix="llgan-matrix-") as folder:
        matrix = Path(folder) / "run.json"
        dump_json(matrix, config)
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
        return run(matrix, args.root.resolve(), True)


if __name__ == "__main__":
    raise SystemExit(main())
