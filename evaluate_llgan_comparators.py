"""Compare all six Accurate-paper methods with fixed field and replay protocols."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from run_llgan_baselines import DATASETS
from run_matrix import dump_json


ROOT = Path(__file__).resolve().parent


def result_directories(root, name):
    if name == "K5Cloud":
        original, adapted = "llgan-k5-official/K5Cloud-llgan", "llgan-calibrated/K5Cloud"
    elif name == "Systor":
        original, adapted = "llgan-systor-single/Systor-llgan", "llgan-systor-single/Systor-adapted"
    else:
        original, adapted = f"llgan-original/{name}", f"llgan-stochastic-rank/{name}"
    methods = {"LLGAN": root / original, "LLGAN-adapted": root / adapted,
               "OGAN": root / "llgan-gan-baselines-ogan" / f"{name}-OGAN",
               "TraceRAR": root / "llgan-tracerar" / name}
    for method in ("LCGAN", "WLCGAN", "WLLGAN"):
        directory = f"llgan-gan-baselines-{method.lower()}"
        if name != "K5Cloud":
            directory += "-other"
        methods[method] = root / directory / f"{name}-{method}"
    return methods


def execute(entry, log_path, script, options):
    command = [sys.executable, str(ROOT / "src" / script), *map(str, options)]
    with log_path.open("xb") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=900)
    return {"command": command, "returncode": result.returncode, "result": str(entry), "log": str(log_path)}


def evaluate(root, output, name, replay):
    source, schema, _ = DATASETS[name]
    input_path = (ROOT / source).resolve()
    working = output / name
    working.mkdir(parents=True, exist_ok=False)
    cases = result_directories(root, name)
    results = {}
    for method, model in cases.items():
        path = working / f"{method}-mmd.json"
        metrics = execute(path, path.with_suffix(".log"), "accurate_evaluate.py",
                          ["--input", input_path, "--run", model, "--output", path,
                           "--common-fields", "timestamp", "opcode", "offset", "size"])
        results[method] = {"mmd": metrics}
        if metrics["returncode"] == 0:
            stats = json.loads(path.read_text())
            metrics["mmd_mean"] = stats["mmd_mean"]
            metrics["write_fraction_abs_error_pp"] = stats["write_fraction_abs_error_pp"]
        if replay:
            out = working / f"{method}-replay"
            path = out / "result.json"
            result = execute(path, out.with_suffix(".log"), "accurate_replay.py",
                             ["--input", input_path, "--run", model, "--output", out,
                              "--executable", replay])
            if result["returncode"] == 0:
                result["iops_relative_error"] = json.loads(path.read_text())["iops_relative_error"]
            results[method]["replay"] = result
        dump_json(working / "matrix.json", results)
        print(name, method, metrics["returncode"], flush=True)
    cache = working / "cache.json"
    cache_options = ["--input", input_path, "--schema", schema, "--output", cache]
    for method, model in cases.items():
        cache_options.extend(("--run", f"{method}={model}"))
    results["cache"] = execute(cache, cache.with_suffix(".log"), "accurate_cache.py", cache_options)
    dump_json(working / "matrix.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=lambda x: Path(x).resolve())
    parser.add_argument("output", type=lambda x: Path(x).resolve())
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument("--replay", type=lambda x: Path(x).resolve())
    args = parser.parse_args()
    for dataset in args.dataset or DATASETS:
        evaluate(args.root, args.output, dataset, args.replay)
