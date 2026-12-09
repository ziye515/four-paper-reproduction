"""Submit and collect new CUDA seeds for K5 chronological calibration."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from run_ppgan_parallel import publish, read_json


SEEDS = (2191, 3727)


def confirm(root, raw):
    experiment = root / "k5-long-drift"
    fit = experiment / "development-60000.csv.gz"
    manifest = experiment / "development-60000.csv.sampling.json"
    prototype = json.loads((experiment / "log-iat" / "result.json").read_text(encoding="utf-8"))["config"]
    cli_config = {key: value for key, value in prototype.items()
                  if key not in {"output", "cuda_budget_mib"} and value is not None and value is not False}
    cli_config.update(input=str(fit), sampling_manifest=str(manifest), generate=837146, device="cuda")
    queue = root / "extra_cases.json"
    experiments = read_json(queue)
    if experiments is None:
        raise ValueError(f"could not read training queue {queue}")
    cases = {row["id"]: row for row in experiments}
    keys = {seed: f"K5Cloud-v0-phase-confirm-s{seed}" for seed in SEEDS}
    for seed, case_id in keys.items():
        case = dict(id=case_id, dataset="K5Cloud-v0", variant="Log-IAT phase calibration", stage="diagnostic",
                    config={**cli_config, "seed": seed})
        if cases.setdefault(case_id, case) != case:
            raise ValueError(f"the queue already has a different case under {case_id}")
    if len(cases) != len(experiments):
        publish(queue, list(cases.values()))
    print(f"Queued {', '.join(keys.values())}", flush=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    source = Path(__file__).with_name("src")
    while keys:
        state = {case["id"]: case["state"] for case in read_json(root / "status.json", {}).get("cases", [])}
        for seed, case_id in list(keys.items()):
            if state.get(case_id) in {"failed", "missing-input"}:
                raise RuntimeError(f"training failed for {case_id}")
            if not (root / "scores" / f"{case_id}.json").is_file():
                continue
            base = root / "training" / case_id
            out = experiment / f"seed-{seed}"
            evaluated = out / "phases.json"
            if not (out / "phase-sector" / "result.json").is_file():
                subprocess.run([sys.executable, "-Bu", source / "accurate_k5_phase_calibration.py",
                                "--fit", fit, "--manifest", manifest, "--run", base, "--output", out],
                               check=True, env=env)
            if not evaluated.is_file():
                subprocess.run([sys.executable, "-Bu", source / "accurate_k5_phases.py",
                                "--input", raw, "--fit", fit, "--manifest", manifest, "--records", "837146",
                                "--runs", base, out / "phase", out / "phase-sector", "--output", evaluated],
                               check=True, env=env)
            print(evaluated, flush=True)
            del keys[seed]
        if keys:
            time.sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    confirm(args.root.resolve(), args.input.resolve())
