"""Generate 10k events from the native-warm-up descriptors."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

from bounded_run import bounded
from diffgen_systor_warmup import trace_rows


OBJECTS = {"TRAGEN": 70_000_000, "JEDI": 20_000_000}


def reference(source, destination, skip, count, input_format):
    with destination.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("Timestamp", "ID", "Size"))
        written = 0
        for index, row in enumerate(trace_rows(source, input_format)):
            if index >= skip:
                writer.writerow(row)
                written += 1
                if written == count:
                    break
    if written != count:
        raise ValueError("short native reference")


def generate(args):
    report = json.loads((args.modelers / "input.json").read_text())
    dataset = report.get("input_format", "systor")
    args.output.mkdir(parents=True)
    for folder in ("src", "configs", "third_party"):
        (args.output / folder).symlink_to(args.diffgen / folder, target_is_directory=True)
    (args.output / "env").symlink_to(Path(sys.executable).parent.parent, target_is_directory=True)
    script_dir = args.output / "scripts"
    script_dir.mkdir()
    for name in ("stage_original_generation.py", "run_staged_original.py"):
        shutil.copy2(args.diffgen / "scripts" / name, script_dir / name)
    processed = args.output / "data" / "processed"
    processed.mkdir(parents=True)
    skip = report.get("source_start_row_zero_based", 0) + report["warmup_rows"]
    reference(Path(report["source"]), processed / f"{dataset}.csv", skip,
              report["rows_after_warmup"], dataset)
    history = {}
    for method, object_limit in OBJECTS.items():
        initial = args.modelers / method
        measured = json.loads((initial / "result.json").read_text())
        if not measured.get("complete"):
            raise ValueError(f"native {method} descriptor fit is incomplete")
        target = args.output / "results" / "original" / dataset / method
        target.mkdir(parents=True)
        shutil.copytree(initial / "descriptors", target / "descriptors")
        upstream_report = {**measured, "seconds": measured.get("seconds"),
                           "input_mapping": measured["coordinate_spec"], "coordinate_spec": None}
        (target / "modeler-result.json").write_text(json.dumps(upstream_report, indent=2) + "\n")
        commands = {
            "stage": ["stage_original_generation.py", "--dataset", dataset, "--method", method],
            "generate": ["run_staged_original.py", "--dataset", dataset, "--method", method,
                         "--cpu-seconds", str(args.timeout), "--max-presampled-objects", str(object_limit)],
        }
        status = history[method] = {}
        for name, (script, *options) in commands.items():
            command = [sys.executable, str(script_dir / script), *options]
            with (target / f"{name}.log").open("x") as log:
                rc = bounded(command, args.timeout, log)
            status[name] = {"command": command, "returncode": rc}
            print(json.dumps({"method": method, "phase": name, "returncode": rc}), flush=True)
            if rc:
                break
        (args.output / "outcomes.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("modelers", "diffgen", "output"):
        p.add_argument(name, type=lambda text: Path(text).resolve())
    p.add_argument("--timeout", type=int, default=450)
    args = p.parse_args()
    if not 1 <= args.timeout <= 3600:
        p.error("timeout must be between one second and one hour")
    generate(args)
