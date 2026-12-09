"""Verify balanced btreplay experiments and summarize per-run evidence."""
import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
import re
from statistics import median
import struct


VARIANTS = ("real", "generated", "real-control")


def encoded_trace(directory):
    path, = directory.glob("*.replay.0")
    data = path.read_bytes()
    version, start_ns, bunches, requests = struct.unpack_from("<4Q", data)
    assert (version, start_ns) == (0x10000, 0), path
    cursor = 32
    previous_time = 0
    observed = Counter()
    payload = hashlib.sha256()
    for _ in range(bunches):
        count, timestamp = struct.unpack_from("<2Q", data, cursor)
        cursor += 16
        assert 1 <= count <= 8 and timestamp >= previous_time, path
        payload.update(data[cursor:cursor + count * 24])
        previous_time = timestamp
        for _ in range(count):
            sector, length, read = struct.unpack_from("<2QI4x", data, cursor)
            cursor += 24
            assert read in (0, 1) and length > 0 and length % 512 == 0, path
            assert sector + length // 512 <= 1024 * 2048, path
            observed["writes"] += 1 - read
            observed["read_sectors" if read else "written_sectors"] += length // 512
            observed["requests"] += 1
    assert cursor == len(data) and requests == observed["requests"], path
    info = json.loads((directory / "input.json").read_text())
    assert info["bunches"] == bunches and all(info[k] == v for k, v in observed.items()), path
    return path, data, info, payload.hexdigest()


def audit_run(experiments, directory, backend, target, variants, prior, bunch_window, *, real_start_record=0):
    result = json.loads((directory / "result.json").read_text())
    expected = {"records": 60_000, "real_start_record": real_start_record, "real_control": "real-control" in variants,
                "instrumented": True, "file_mib": 1024, "repetitions": 18,
                "bunch_window_us": bunch_window, "acceleration": 0, "sparse_precondition": False}
    assert all(result["config"][key] == value for key, value in expected.items()), directory
    assert result["loop_direct_io"] and result["backend_filesystem"] == backend, directory
    assert result["backend_preconditioned_bytes"] == result["backend_logical_bytes"] == 2**30, directory
    assert Counter(map(tuple, result["orders"])) == dict.fromkeys(permutations(variants), 3), directory
    replay = {}
    assert set(result["reports"]) == set(variants), directory
    for variant in variants:
        path, data, info, request_digest = encoded_trace(directory / variant)
        if variant in prior:
            assert data == prior[variant], path
        rows = result["reports"][variant]
        assert len(rows) == 18, path
        for index, row in enumerate(rows, 1):
            log = (directory / f"{index}-{variant}.log").read_text(errors="replace")
            timing, = re.findall(r"^MEASURED_BTREPLAY_NS (\d+) (\d+)$", log, re.MULTILINE)
            for key, time_ns in zip(("submission_seconds", "completion_seconds"), timing):
                assert math.isclose(row[key], int(time_ns) * 1e-9), path
            assert 0 < row["submission_seconds"] <= row["completion_seconds"] <= row["seconds"], path
            assert math.isclose(row["iops"], 60_000 / row["seconds"]), path
            assert math.isclose(row["completion_iops"], 60_000 / row["completion_seconds"]), path
            assert row["command"][-2:] == ["-N", path.name.split(".")[0]], path
            counters = row["loop_block_counter_delta"]
            assert counters["read_sectors"] >= info["read_sectors"], path
            assert counters["written_sectors"] == info["written_sectors"], path
        replay[variant] = {
            "path": path.relative_to(experiments).as_posix(),
            "sha256": hashlib.sha256(data).hexdigest(),
            "request_payload_sha256": request_digest,
            "input": info,
            "median_seconds": median(row["seconds"] for row in rows),
            "median_submission_seconds": median(row["submission_seconds"] for row in rows),
            "median_completion_seconds": median(row["completion_seconds"] for row in rows),
            "median_other_wall_seconds": median(row["seconds"] - row["completion_seconds"] for row in rows),
            "median_drain_seconds": median(row["completion_seconds"] - row["submission_seconds"] for row in rows),
            "median_kernel_requests": {
                name: median(row["loop_block_counter_delta"][name] for row in rows)
                for name in ("read_requests", "write_requests")
            },
        }
    comparisons = result["comparisons"]
    summary = {}
    for variant, metrics in comparisons.items():
        summary[variant] = {}
        for key, iops, values in (("wall", "iops", metrics),
                                  ("aio", "completion_iops", metrics["internal_completion"])):
            actual = [row[iops] for row in result["reports"]["real"]]
            comparison = [row[iops] for row in result["reports"][variant]]
            paired = [abs(b / a - 1) for a, b in zip(actual, comparison)]
            overall = abs(median(comparison) / median(actual) - 1)
            assert math.isclose(overall, values["iops_relative_error"], abs_tol=1e-12), directory
            assert paired == values["paired_absolute_iops_relative_errors"], directory
            summary[variant][key] = {
                "relative_error": overall,
                "paired_relative_errors": paired,
                "paired_median": median(paired),
                "rounds_at_paper_threshold": sum(value <= target for value in paired),
            }
    summary_log = directory.with_name(directory.name + ".log")
    assert json.loads(summary_log.read_text())["comparisons"] == comparisons, summary_log
    return {
        "path": directory.relative_to(experiments).as_posix(),
        "paper_iops_relative_error": target,
        "config": result["config"],
        "orders": result["orders"],
        "replay": replay,
        "comparisons": summary,
    }


def audit(experiments, targets):
    """Audit the exact published r23 protocol against its r22 source inputs."""
    root = experiments / "llgan-replay/r23-real-control"
    output = {}
    for dataset, target in targets.items():
        r22 = experiments / "llgan-replay/r22-sector-only" / dataset
        prior = {
            variant: encoded_trace(r22 / ("sector" if variant == "generated" else "real"))[1]
            for variant in VARIANTS
        }
        for backend in ("ext4", "tmpfs"):
            directory = root / f"{backend}-{dataset}"
            output[directory.name] = audit_run(experiments, directory, backend, target, VARIANTS, prior, 10_000)
    return output


def audit_size_control(experiments):
    root = experiments / "llgan-replay/r24-k5-size-bunch"
    variants = ("real", "generated", "size-sector")
    prior_directory = experiments / "llgan-replay/r23-real-control/tmpfs-K5Cloud"
    prior = {variant: encoded_trace(prior_directory / variant)[1] for variant in variants[:2]}
    output = {}
    for bunch_window in (10_000, 0):
        if not bunch_window:
            prior = {}
        for backend in ("tmpfs", "ext4"):
            directory = root / f"{backend}-{bunch_window}"
            result = audit_run(experiments, directory, backend, 0.0587, variants, prior, bunch_window)
            inputs = {label: row["input"] for label, row in result["replay"].items()}
            assert inputs["generated"]["writes"] == inputs["size-sector"]["writes"]
            assert inputs["generated"]["bunches"] == inputs["size-sector"]["bunches"]
            for label, info in inputs.items():
                if bunch_window:
                    prior[label] = encoded_trace(directory / label)[1]
                else:
                    assert info["bunches"] == 7500
                    earlier = output[f"{backend}-10000"]["replay"][label]
                    assert all(info[key] == earlier["input"][key] for key in info if key != "bunches")
                    assert result["replay"][label]["request_payload_sha256"] == earlier["request_payload_sha256"]
                    prior[label] = encoded_trace(directory / label)[1]
            output[directory.name] = result
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", type=Path)
    parser.add_argument("--update-audit", action="store_true")
    parser.add_argument("--size-control", action="store_true", help="Verify the r24 K5Cloud factorial replay")
    args = parser.parse_args()
    if args.size_control:
        key = "r24_k5_size_bunch"
        runs = audit_size_control(args.experiments)
    else:
        key = "r23_real_control"
        runs = audit(args.experiments, {"K5Cloud": 0.0587, "Systor": 0.0879})
    if args.update_audit:
        path = args.experiments / "reproduction-audit.json"
        report = json.loads(path.read_text())
        report[key] = runs
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pending.replace(path)
    for name, run in runs.items():
        print(name, json.dumps({
            variant: {key: {k: v for k, v in stats.items() if k != "paired_relative_errors"}
                      for key, stats in comparison.items()}
            for variant, comparison in run["comparisons"].items()
        }))
