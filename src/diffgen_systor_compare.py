"""Fit DiffGen to the same 10,000 post-warm-up requests as JEDI and TRAGEN."""
import argparse
import json
from pathlib import Path
import sys


def compare(diffgen, workspace, device, dataset, allow_missing, reuse_generated):
    sys.path.insert(0, str(diffgen / "src"))
    from diffgen import experiment
    from diffgen.common import FIELDS, config, sha256

    experiment.ROOT = workspace
    classifier = workspace / "results" / "classifier"
    classifier.mkdir(parents=True, exist_ok=True)
    rf = classifier / "rf.joblib"
    if not rf.exists():
        rf.symlink_to(diffgen / "results" / "classifier" / "rf.joblib")
    source = workspace / "data" / "processed" / f"{dataset}.csv"
    original_config = diffgen / "configs" / "paper.json"
    setup = config(original_config)
    reference_sha256 = sha256(source)
    native = workspace / "results"
    fields = {}
    for field in FIELDS:
        folder = native / "native-diffgen" / dataset / "DiffGen" / field
        neural_result = folder / "result.json"
        if not (reuse_generated and neural_result.is_file() and (folder / "generated.npy").is_file()):
            experiment.run_field(dataset, "DiffGen", field, setup, device=device,
                                 output_root="results/native-diffgen")
        neural = json.loads(neural_result.read_text())
        if neural["input_sha256"] != reference_sha256 or neural["config"] != setup:
            raise ValueError(f"DiffGen {field} was generated with a different reference or config")
        fields[field] = neural["metrics"]
    comparisons = {}
    unavailable = {}
    for method in ("JEDI", "TRAGEN"):
        differences = {}
        for field in FIELDS:
            baseline_result = native / "main" / dataset / method / field / "result.json"
            if allow_missing and not baseline_result.is_file():
                unavailable.setdefault(method, []).append(field)
                continue
            baseline = json.loads(baseline_result.read_text())
            if reference_sha256 != baseline["input_sha256"]:
                raise ValueError(f"{method} and DiffGen used different {dataset} references")
            differences[field] = {key: {"DiffGen": fields[field][key], method: baseline["metrics"][key]}
                                  for key in ("MSE", "MAE", "MMD", "ED")}
        comparisons[method] = differences
    result = {"scope": f"Independent rerun on a 10k {dataset} segment after 10GB of native object warm-up",
              "config": str(original_config), "config_sha256": sha256(original_config),
              "reference_sha256": reference_sha256, "rf_model_sha256": sha256(rf),
              "device": device, "diffgen": fields, "comparisons": comparisons, "unavailable": unavailable}
    (workspace / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("diffgen", type=lambda text: Path(text).resolve())
    p.add_argument("workspace", type=lambda text: Path(text).resolve())
    p.add_argument("--device", default="cpu")
    p.add_argument("--dataset", choices=("systor", "rocksdb"), default="systor")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--reuse-generated", action="store_true")
    args = p.parse_args()
    compare(args.diffgen, args.workspace, args.device, args.dataset, args.allow_missing, args.reuse_generated)
