"""Bundle selected experimental evidence, executable source and checked hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
SAFE_RESULT_SUFFIXES = {".json", ".log", ".status", ".csv", ".txt", ".xml", ".npz", ".png"}
FULL_REPLAY_DIRS = {
    "llgan-original", "llgan-original-feedback", "llgan-stochastic-rank", "llgan-systor-single",
    "llgan-systor-lun-sensitivity", "llgan-evaluation",
    "llgan-k5-sample", "llgan-k5-official", "llgan-tracerar", "llgan-cache", "llgan-calibrated",
    "llgan-gan-baselines-ogan", "llgan-gan-baselines-lcgan", "llgan-gan-baselines-wlcgan",
    "llgan-gan-baselines-wllgan", "llgan-gan-baselines-lcgan-other", "llgan-gan-baselines-wlcgan-other",
    "llgan-gan-baselines-wllgan-other", "ppgan-wdev2", "ppgan-wdev2-full-coverage", "ppgan-wdev2-calibrated",
    "llgan-replay", "llgan-inputs", "llgan-comparator-matrix", "ppgan-relu-512", "ppgan-relu-fp32-microbatch",
    "ppgan-relu-bf16-moments",
    "ppgan-sqrt-histogram", "ppgan-histogram-probability", "ppgan-histogram-carry", "ppgan-address-support",
    "ppgan-address-rank", "ppgan-critic-norm",
    "ppgan-sparse-bf16-192", "ppgan-sparse-bf16-192-r2",
    "ppgan-calibrated", "ppgan-heat", "ppgan-mqsim", "ppgan-figures", "ppgan-extra-volumes", "ppgan-tencent",
    "tracediff-author-r2", "tracediff-author-longer", "tracediff-bounded", "tracediff-palsyn",
    "tracediff-progressive",
    "diffgen-native-systor", "diffgen-native-systor-generation", "diffgen-native-systor-generation-r2",
    "diffgen-native-rocksdb", "diffgen-native-rocksdb-generation", "diffgen-rocksdb-probe",
    "diffgen-native-rocksdb-reuse-screen", "diffgen-native-rocksdb-reuse-generation",
}
DIFFGEN_RELEASE_FILES = (
    "RESULTS.md", "README.md", "docs/protocol.md", "docs/scale-adapted-protocol.md",
    "results/claim-assessment.json", "results/completion-audit.json", "results/utility-audit.json",
    "results/paper-comparison.csv", "results/cache/utility-hr.csv", "results/device-comparison/dataset-timings.csv",
    "results/release/DiffGen-source-results.zip", "evidence/third-party-commits.json",
    "results/classifier/rf.joblib",
    "evidence/tracerar-analysis-compat.patch", "scripts/build_tracerar.py",
    "scripts/stage_original_generation.py", "scripts/run_staged_original.py", "scripts/scale_adapted_campaign.py",
)
PREPARED_TRACE_FILES = {"input.json", "normalization_stats.json", "split_distribution_report.json",
                        "train_idx.txt", "test_idx.txt", "val_idx.txt"}
MODEL_CHECKPOINTS = {"best_model.pth", "checkpoint.pt", "model.pt", "stage.latest.pt", "stage.fp32-stop.pt"}
SMALL_SOURCE_INPUTS = {"k5cloud-sample.bz2", "K5CLOUD-LICENSE.txt", "k5cloud-part001-volume0-full.csv.gz",
                       "systor-official-single-file.csv.gz"}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            sha.update(block)
    return sha.hexdigest()


def bundle_entries(experiments, diffgen):
    for folder in ("src", "configs"):
        for path in sorted((ROOT / folder).iterdir()):
            if path.is_file():
                yield path, path.relative_to(ROOT)
    for pattern in ("*.md", "*.py", "*.txt", "*.sh"):
        for path in sorted(ROOT.glob(pattern)):
            yield path, path.relative_to(ROOT)
    for path in sorted((ROOT / "data").iterdir()):
        if path.name in SMALL_SOURCE_INPUTS or path.name.endswith(".provenance.json"):
            yield path, path.relative_to(ROOT)
    source_data = json.loads((ROOT / "data/source-data.provenance.json").read_text(encoding="utf8"))
    for name in sorted(source_data):
        if name.startswith("../data/"):
            path = (ROOT / name).resolve()
            yield path, Path("inputs") / path.relative_to(ROOT.parent / "data")
    upstream = ROOT / "external" / "TraceDiff"
    for path in sorted(upstream.rglob("*")):
        if not path.is_file() or {".git", "__pycache__"}.intersection(path.parts):
            continue
        yield path, Path("external/TraceDiff") / path.relative_to(upstream)
    for path in sorted(experiments.rglob("*")):
        relative = path.relative_to(experiments)
        if (not path.is_file() or path.is_symlink() or "__pycache__" in relative.parts
                or ".private" in path.name):
            continue
        if len(relative.parts) == 1 and path.suffix in {".json", ".log"}:
            yield path, Path("evidence") / relative
        if relative.parts[0] not in FULL_REPLAY_DIRS:
            continue
        if relative.parts[:2] == ("ppgan-mqsim", "hm_0-sqrt-neighbor-addresses-window2") and path.suffix != ".log":
            continue  # Interrupted attempt; the complete replay is recorded in the serial directory.
        if relative.parts[0].startswith("tracediff-") and "data" in relative.parts:
            if path.name not in PREPARED_TRACE_FILES and not ("segments" in relative.parts and path.suffix == ".csv"):
                continue
        if (relative.parts[0] == "llgan-inputs" and not path.name.endswith(".provenance.json")
                and path.name not in ("k5cloud-part001-full-list.txt", "validate-downloaded-k5cloud-volume0.log")):
            continue
        if "device-ddim-probe" in relative.parts or path.name == "newtrace.csv":
            continue
        if ((relative.parts[0] == "ppgan-extra-volumes" and path.name.endswith(".csv.gz"))
                or (relative.parts[0] == "ppgan-tencent" and path.name.endswith(".lcs.zst"))
                or (relative.parts[0] == "llgan-systor-lun-sensitivity" and path.name.endswith(".csv.gz"))
                or (relative.parts[0] == "llgan-replay"
                    and relative.parts[1] in {"r25-k5-suffix", "r32-financial-periods"}
                    and path.name == "development-60000.csv.gz")
                or (relative.parts[0] == "diffgen-rocksdb-probe" and path.name in
                    {"ssdtrace-00-first-8mib.gz", "ssdtrace-00-first-24mib.gz"})):
            yield path, Path("evidence") / relative
            continue
        if (path.suffix in SAFE_RESULT_SUFFIXES or
                (relative.parts[0].startswith("diffgen-native-") and path.suffix in {".py", ".npy"}) or path.name in
                MODEL_CHECKPOINTS | {"nvme-completions.bin", "requests.trace", "btreplay.c"}
                or (relative.parts[0] in {"tracediff-progressive", "tracediff-author-longer"}
                    and path.name == "final_model.pth")
                or path.name.endswith("-latency-ns.bin") or ".replay." in path.name):
            yield path, Path("evidence") / relative
    for path in sorted((experiments / "deps").glob("*.log")):
        yield path, Path("evidence/build") / path.name
    for name in DIFFGEN_RELEASE_FILES:
        yield diffgen / name, Path("evidence/DiffGen") / name
    for directory in ("results/scale-adapted", "results/sweeps/upstream-independent-length", "results/classifier", "logs"):
        for path in sorted((diffgen / directory).rglob("*")):
            if path.is_file() and (path.suffix in SAFE_RESULT_SUFFIXES | {".npy", ".md"}) and "work" not in path.parts:
                yield path, Path("evidence/DiffGen") / path.relative_to(diffgen)
    for path in sorted((diffgen / "results" / "main").rglob("checkpoint.pt")):
        yield path, Path("evidence/DiffGen") / path.relative_to(diffgen)


def pack(args):
    out = args.output
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    source_data = json.loads((ROOT / "data/source-data.provenance.json").read_text(encoding="utf8"))
    pinned = {("inputs/" + name.removeprefix("../data/") if name.startswith("../data/") else name): value
              for name, value in source_data.items()}
    metadata = []
    seen = set()
    with tempfile.TemporaryDirectory(prefix=".archive-", dir=out.parent) as directory:
        pending = Path(directory) / out.name
        with zipfile.ZipFile(pending, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3,
                             strict_timestamps=False) as archive:
            for source, name in bundle_entries(args.experiments, args.diffgen):
                archived_name = name.as_posix()
                if archived_name in seen:
                    raise ValueError(f"duplicate archive path {archived_name}")
                seen.add(archived_name)
                archive.write(source, archived_name)
                with archive.open(archived_name) as stream:
                    h = hashlib.sha256()
                    for packet in iter(lambda: stream.read(2**20), b""):
                        h.update(packet)
                entry = {"path": archived_name, "sha256": h.hexdigest(),
                         "bytes": archive.getinfo(archived_name).file_size}
                expected = pinned.get(archived_name)
                if expected and any(entry[key] != expected[key] for key in ("bytes", "sha256")):
                    raise ValueError(f"source data failed provenance check: {archived_name}")
                metadata.append(entry)
            if missing := pinned.keys() - seen:
                raise ValueError(f"source data missing from archive: {sorted(missing)}")
            archive.writestr("MANIFEST.json", json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
        with zipfile.ZipFile(pending) as archive:
            error = archive.testzip()
            if error:
                raise ValueError(f"failed CRC for {error}")
        pending.rename(out)
    checksum = digest(out)
    out.with_suffix(".sha256").write_text(f"{checksum}  {out.name}\n")
    print(json.dumps({"file": str(out), "sha256": checksum, "files": len(metadata), "bytes": out.stat().st_size}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("experiments", "diffgen", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    if args.output.suffix != ".zip":
        p.error("output must be a .zip file")
    pack(args)
