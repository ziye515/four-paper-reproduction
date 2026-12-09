"""Score one finished PPGAN checkpoint against the six fixed reference workloads."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import ppgan_evaluate
import ppgan_heat
import ppgan_sample_checkpoint


def run(root, case, volume):
    audit = root / "paper-audit"
    train = root / "training" / case
    cfg = json.loads((train / "result.json").read_text())["config"]
    output = audit / "additional-16" / case
    final = audit / (case + "-common-references-evaluation.json")
    if final.exists() and (output / "rf.json").exists():
        return
    torch.set_num_threads(2)
    with TemporaryDirectory(dir=audit) as folder:
        work = Path(folder)
        candidate = work / "candidate"
        ppgan_sample_checkpoint.sample(train, candidate, 1204, volume)
        ppgan_heat.evaluate(argparse.Namespace(run=candidate, input=Path(cfg["input"]),
            output=candidate / "rf.json", evaluation_half=None, seed=1204, rows=50000))
        common = work / "references"
        common.mkdir()
        for name in ("hm_0", "usr_0", "proj_0", "wdev_0", "10029", "10039"):
            origin = candidate if name == volume else audit / "baseline-16" / name
            (common / name).symlink_to(origin, target_is_directory=True)
        comparison = work / "common.json"
        ppgan_evaluate.evaluate(common, comparison, 1204)
        output.mkdir(parents=True, exist_ok=True)
        for file in candidate.iterdir():
            file.replace(output / file.name)
        comparison.replace(final)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("case")
    p.add_argument("--volume", default="wdev_0")
    args = p.parse_args()
    run(args.root.resolve(), args.case, args.volume)
