"""Queue confirmation runs and evaluate LLGAN output with fixed local protocols."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_ppgan_parallel import available_ram, publish, read_json


FAMILIES = {
    "Financial1": "Financial1", "Financial2": "Financial1",
    "K5Cloud-v0": "K5Cloud", "K5Cloud-v10": "K5Cloud", "K5Cloud-v32": "K5Cloud",
    "Systor-LUN0": "Systor", "Systor-LUN1": "Systor", "Systor-LUN6": "Systor",
    **{f"Systor-sorted-LUN{lun}": "Systor" for lun in (0, 2, 3, 4, 6)},
    "WebSearch1": "WebSearch1", "WebSearch2": "WebSearch1",
}
VARIANTS = {
    "paper": dict(discriminator_feedback=True),
    "adapted": dict(scale="rank", stochastic_opcode=True, sequence_weight=5),
    "transitions": dict(scale="rank", stochastic_opcode=True, sequence_weight=5, transition_weight=4),
}
TERMINAL = {"scored", "failed", "missing-input"}


def queue_update_ratio_cases(cases, extra):
    for case in cases:
        if case["dataset"] not in ("Financial1", "K5Cloud-v0", "Systor-LUN0", "WebSearch1"):
            continue
        if case["id"] != f"{case['dataset']}-paper":
            continue
        for rounds in (1, 2, 5):
            key = f"{case['dataset']}-paper-g{rounds}"
            if key not in extra:
                extra[key] = dict(id=key, dataset=case["dataset"], variant=f"paper-g{rounds}",
                                  config=dict(case["config"], g_rounds=rounds), stage="sensitivity")


def queue_oltp_parameter_sweep(cases, extra):
    base = next((case for case in cases if case["id"] == "Financial1-paper"), None)
    if base is None:
        return
    settings = {
        f"b{batch}-t{steps}": dict(batch=batch, steps=steps)
        for batch, steps in itertools.product((20, 50, 100, 150), (5, 10, 15, 20))
    }
    for generator, discriminator in ((1, 1), (4, 7), (7, 4), (7, 10), (10, 7)):
        settings[f"lr{generator}-{discriminator}"] = dict(
            steps=10, g_lr=generator / 10000, d_lr=discriminator / 10000)
    for layers in (2, 4, 8):
        settings[f"layers{layers}-{layers}"] = dict(g_layers=layers, d_layers=layers)
    settings["layers1-2"] = dict(g_layers=1, d_layers=2)
    for batch, steps, generator, discriminator in itertools.product(
        (20, 50, 100, 150), (5, 10, 15, 20), (1, 4, 7, 10), (1, 4, 7, 10)
    ):
        if (generator, discriminator) == (10, 10):
            continue
        if batch == base["config"]["batch"] and steps == 10 and f"lr{generator}-{discriminator}" in settings:
            continue
        settings[f"grid-b{batch}-t{steps}-lr{generator}-{discriminator}"] = dict(
            batch=batch, steps=steps, g_lr=generator / 10000, d_lr=discriminator / 10000, device="cuda")
    for name, overrides in settings.items():
        key = f"Financial1-fig7-{name}"
        if key not in extra:
            config = dict(base["config"], epochs=50, generate=60000)
            config.update(overrides)
            extra[key] = dict(id=key, dataset=base["dataset"], variant=f"论文参数 · {name}",
                              config=config, stage="sensitivity")


def queue_gan_comparators(cases, extra):
    main_datasets = {"Financial1", "K5Cloud-v0", "Systor-LUN0", "WebSearch1"}
    for case in cases:
        dataset = case["dataset"]
        if dataset not in main_datasets or case["id"] != f"{dataset}-paper":
            continue
        for method in ("LLGAN", "OGAN", "LCGAN", "WLCGAN", "WLLGAN"):
            key = f"{dataset}-{method}"
            if key not in extra:
                config = dict(case["config"], method=method, epochs=100)
                if method != "LLGAN":
                    config.pop("discriminator_feedback", None)
                extra[key] = dict(id=key, dataset=dataset, variant=method, config=config, stage="baseline")


def queue_generator_initialization(cases, extra):
    for case in cases:
        dataset = case["dataset"]
        if dataset not in ("Financial1", "K5Cloud-v0", "Systor-LUN0", "WebSearch1"):
            continue
        if case["id"] != f"{dataset}-paper":
            continue
        for name, changes in (
            ("default-output", {}),
            ("normal-output", {"normal_generator_output": True}),
        ):
            key = f"{dataset}-paper-{name}"
            config = dict(case["config"], device="cuda", **changes)
            extra.setdefault(key, dict(id=key, dataset=dataset, variant=name,
                                       config=config, stage="sensitivity"))


def queue_discriminator_feedback(cases, extra):
    for case in cases:
        dataset = case["dataset"]
        if case["id"] != f"{dataset}-paper-default-output":
            continue
        for method, feedback in (("LLGAN", False), ("WLLGAN", False), ("WLLGAN", True)):
            mode = "on" if feedback else "off"
            key = f"{dataset}-{method}-feedback-{mode}"
            config = dict(case["config"], method=method, discriminator_feedback=True)
            if not feedback:
                config["zero_discriminator_feedback"] = True
            extra.setdefault(key, dict(id=key, dataset=dataset, variant=f"{method} feedback {mode}",
                                       config=config, stage="diagnostic", discriminator_feedback_study=True))


def candidate_inputs(root, extra):
    datasets = [
        (f"K5Cloud-v{volume}", f"k5cloud-part001-volume{volume}-full.csv.gz", "k5", 800000)
        for volume in (10, 32)
    ] + [
        (f"Systor-sorted-LUN{lun}", f"Systor-LUN{lun}-sorted-million.csv.gz", "systor", 1000000)
        for lun in (0, 2, 3, 4, 6)
    ]
    for dataset, filename, schema, generated_rows in datasets:
        input_path = root / "inputs" / filename
        if not input_path.with_suffix(".provenance.json").is_file():
            continue
        for variant, overrides in VARIANTS.items():
            key = f"{dataset}-{variant}"
            if key not in extra:
                config = dict(input=str(input_path), schema=schema, records=60000, split_steps=60,
                              epochs=12, generate=generated_rows, steps=12, batch=100, eval_rows=4096,
                              threads=1, **overrides)
                extra[key] = dict(id=key, dataset=dataset, variant=variant, config=config, stage="screen")


def queue_cpu_diagnostics(root, extra):
    for dataset, filename, schema in (
        ("Financial1", "Financial1.spc.bz2", "spc"),
        ("Systor-LUN0", "systor-official-single-file.csv.gz", "systor"),
        ("K5Cloud-v0", "k5cloud-part001-volume0-full.csv.gz", "k5"),
        ("WebSearch1", "WebSearch1.spc.bz2", "spc"),
    ):
        key = f"{dataset}-cpu-transition-ratio"
        if key not in extra:
            inputs = root.parent / "llgan-inputs" if schema == "k5" else root / "inputs"
            config = dict(input=str(inputs / filename), schema=schema, records=60000,
                          split_steps=60, epochs=12, generate=800000 if schema == "k5" else 1000000, steps=12, batch=100,
                          eval_rows=4096, device="cpu", threads=2, match_train_write_ratio=True,
                          **VARIANTS["transitions"])
            extra[key] = dict(id=key, dataset=dataset, variant="transitions-write-ratio",
                              config=config, stage="diagnostic")


def queue_arrival_gap_models(cases, extra):
    datasets = {"Financial1", "K5Cloud-v0", "Systor-LUN1", "WebSearch1"}
    for case in cases:
        dataset = case["dataset"]
        if dataset not in datasets or case["id"] != f"{dataset}-adapted":
            continue
        key = f"{dataset}-adapted-log-iat"
        if key not in extra:
            config = dict(case["config"], time_encoding="log-iat")
            extra[key] = dict(id=key, dataset=dataset, variant="adapted", config=config,
                              stage="diagnostic", matched_control=case["id"])


def queue_sorted_systor_arrival_pair(cases, extra):
    dataset = "Systor-sorted-LUN0"
    base = next((case for case in cases if case["id"] == f"{dataset}-adapted"), None)
    if base is None:
        return
    absolute = f"{dataset}-adapted-absolute-cuda"
    arrivals = f"{dataset}-adapted-log-iat-cuda"
    for encoding, key, pairing in (
        ("absolute", absolute, {"arrival_comparison": arrivals}),
        ("log-iat", arrivals, {"matched_control": absolute, "arrival_comparison": arrivals}),
    ):
        config = dict(base["config"], device="cuda", time_encoding=encoding)
        extra.setdefault(key, dict(id=key, dataset=dataset, variant="adapted", config=config,
                                   stage="diagnostic", **pairing))


def queue_systor_hour_candidates(root, cases, extra):
    base = next((case for case in cases if case["id"] == "Systor-sorted-LUN0-adapted"), None)
    if base is None:
        return
    for hour, dataset in (("2016022210-LUN0", "Systor-sorted-LUN0"),
                          ("2016022211-LUN2", "Systor-sorted-LUN2")):
        source = root / "inputs" / f"{hour}-sorted-million.csv.gz"
        if not (source.is_file() and source.with_suffix(".provenance.json").is_file()):
            continue
        absolute = f"Systor-{hour}-absolute-cuda"
        arrivals = f"Systor-{hour}-log-iat-cuda"
        for encoding, key, pairing in (
            ("absolute", absolute, {"arrival_comparison": arrivals}),
            ("log-iat", arrivals, {"matched_control": absolute, "arrival_comparison": arrivals}),
        ):
            config = dict(base["config"], input=str(source), device="cuda", time_encoding=encoding)
            extra.setdefault(key, dict(id=key, dataset=dataset, variant=f"适配版 · {hour}",
                                       config=config, stage="diagnostic", **pairing))


def queue_cuda_arrival_controls(root, cases, extra):
    for case in cases:
        if case["state"] != "scored" or not case.get("matched_control"):
            continue
        comparison = read_json(root / "training" / case["id"] / "result.json", {}).get("config")
        original = read_json(root / "training" / case["matched_control"] / "result.json", {}).get("config")
        if not comparison or not original or comparison["device"] == original["device"]:
            continue
        dataset = case["dataset"]
        key = f"{dataset}-adapted-absolute-cuda"
        if key not in extra:
            config = dict(case["config"], time_encoding="absolute", device="cuda")
            extra[key] = dict(id=key, dataset=dataset, variant="adapted", config=config,
                              stage="diagnostic", arrival_comparison=case["id"])


def queue_sampled_arrival_models(root, cases, extra):
    sources = {
        "Financial1": "llgan-replay/r32-financial-periods/development-60000.csv.gz",
        "K5Cloud-v0": "llgan-replay/r25-k5-suffix/development-60000.csv.gz",
        "Systor-LUN1": "llgan-systor-lun-sensitivity/inputs/LUN1-development-periods-60000.csv.gz",
    }
    for case in cases:
        dataset = case["dataset"]
        if dataset not in sources or case["id"] != f"{dataset}-adapted-log-iat":
            continue
        sample = root.parent / sources[dataset]
        manifest = sample.with_suffix(".sampling.json")
        if not sample.is_file() or not manifest.is_file():
            continue
        absolute = f"{dataset}-period-sample-absolute"
        for encoding, key in (("absolute", absolute), ("log-iat", f"{dataset}-period-sample-log-iat")):
            if key not in extra:
                config = dict(case["config"], input=str(sample), sampling_manifest=str(manifest),
                              time_encoding=encoding, device="cuda")
                extra[key] = dict(id=key, dataset=dataset, variant="分段抽样", config=config, stage="diagnostic")
                if encoding == "log-iat":
                    extra[key]["matched_control"] = absolute


def queue_diagnostic_confirmations(cases, extra):
    for case in cases:
        if case["stage"] != "diagnostic" or case["state"] != "scored":
            continue
        systor_pair = (case["dataset"] == "Systor-LUN1" and case["config"].get("sampling_manifest"))
        if not systor_pair and (case["config"].get("time_encoding") == "log-iat"
                                or case["metrics"]["mmd_mean"] > .05):
            continue
        for seed in (1729, 2191, 3727):
            key = f"{case['id']}-confirm-s{seed}"
            if key not in extra:
                extra[key] = dict(id=key, dataset=case["dataset"], variant=case["variant"],
                                  stage="confirm", screened_from=case["id"],
                                  config=dict(case["config"], epochs=50, seed=seed))


def queue_confirmations(cases, extra):
    groups = defaultdict(list)
    for case in cases:
        if case["stage"] == "screen":
            groups[case["dataset"]].append(case)
    for dataset, group in groups.items():
        if any(case["state"] not in TERMINAL for case in group):
            continue
        completed = [case for case in group if case["state"] == "scored"]
        for identity, method in itertools.product(("paper", "adapted"), (1729, 2191, 3727)):
            possible = [case for case in completed if case["config"].get("scale", "minmax") ==
                        ("minmax" if identity == "paper" else "rank")]
            if identity == "paper":
                possible = [case for case in possible if not case["config"].get("stochastic_opcode")]
            if not possible:
                continue
            # Prefer MMD and use the write fraction to break ties.
            pick = min(possible, key=lambda case: (case["metrics"]["mmd_mean"],
                                                   case["metrics"]["write_fraction_abs_error_pp"]))
            key = f"{dataset}-{identity}-confirm-s{method}"
            if key not in extra:
                extra[key] = dict(id=key, dataset=dataset, variant=pick["variant"],
                                  stage="confirm", screened_from=pick["id"],
                                  config=dict(pick["config"], epochs=50, seed=method))


def execute(argv, log):
    with log.open("ab") as stream:
        subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, check=True)


def evaluate_arrivals(root, case, source, results, reference=None):
    scores = {}
    absolute = case["matched_control"] if "matched_control" in case else case["id"]
    log_iat = case.get("arrival_comparison", case["id"])
    extra = []
    input_path = case["config"]["input"]
    scope = ""
    if reference:
        input_path, start, stop = reference
        extra = ["--reference-start-record", str(start), "--reference-records", str(stop),
                 "--common-fields", "timestamp", "opcode", "offset", "size"]
        scope = "-independent"
    for label, key in (("absolute", absolute), ("log-iat", log_iat)):
        path = results / f"arrival-mmd-{label}{scope}.json"
        existing = read_json(path)
        if not existing:
            execute([sys.executable, "-Bu", str(source / "accurate_evaluate.py"),
                     "--input", str(input_path), "--run", str(root / "training" / key),
                     "--arrival-intervals", *extra, "--output", str(path)], results / "arrival-mmd.log")
        scores[label] = read_json(path)["mmd_mean"]
    return scores


def evaluate(root, case, target):
    key, cfg = case["id"], case["config"]
    stage = case["stage"]
    source, results = root / "source", root / "systems" / key
    results.mkdir(parents=True, exist_ok=True)
    trace = root / "training" / key
    cache_file = results / "cache.json"
    cache_rows = 60000
    input_path = Path(cfg["input"])
    length = read_json(input_path.with_suffix(".provenance.json"), {}).get("records")
    sampled_systor = (case["dataset"] == "Systor-LUN1" and cfg.get("sampling_manifest"))
    if stage in ("confirm", "baseline"):
        default_lengths = {"Financial1": 1000000, "Financial2": 1000000,
                           "WebSearch1": 1000000, "WebSearch2": 1000000,
                           "K5Cloud-v0": 837146, "Systor-LUN0": 1768140}
        if case["dataset"] == "Systor-LUN1":
            input_path = input_path.with_name("LUN1-first1000000.csv.gz")
            length = 1000000
        cache_rows = min(cfg["generate"], length or default_lengths.get(case["dataset"], 60000))
    if not cache_file.is_file():
        execute([sys.executable, "-Bu", str(source / "accurate_cache.py"), "--input", str(input_path),
                 "--schema", cfg["schema"], "--run", f"generated={trace}", "--records", str(cache_rows),
                 "--drop-empty-real", "--capacity-mib", "16", "64", "1024", "--output", str(cache_file)],
                results / "cache.log")
    cache = read_json(cache_file)
    summary = {
        "cache_rows": cache["real_records"], "stage": stage,
        "cache": {capacity: {label: 100 * metrics["request_hit_rate"] for label, metrics in rows.items()}
                  for capacity, rows in cache["results_by_capacity_mib"].items()},
    }
    training = read_json(trace / "result.json", {})
    summary["runtime_seconds"] = {phase: training[f"{phase}_seconds"]
                                  for phase in ("train", "generation")
                                  if f"{phase}_seconds" in training}
    if stage == "baseline" and cfg["method"] == "LLGAN":
        tracerar = root / "comparators/TraceRAR" / case["dataset"]
        paired_cache = results / "cache-tracerar.json"
        if (tracerar / "trace.npz").is_file() and not paired_cache.is_file():
            execute([sys.executable, "-Bu", str(source / "accurate_cache.py"), "--input", str(input_path),
                     "--schema", cfg["schema"], "--records", str(cache_rows), "--drop-empty-real",
                     "--run", f"LLGAN={trace}", "--run", f"TraceRAR={tracerar}",
                     "--capacity-mib", "16", "64", "1024", "--output", str(paired_cache)],
                    results / "cache-tracerar.log")
        if paired := read_json(paired_cache):
            summary["cache_tracerar_merged_volumes"] = {
                capacity: {label: 100 * metrics["request_hit_rate"] for label, metrics in rows.items()}
                for capacity, rows in paired["results_by_capacity_mib"].items()
            }
    if case.get("matched_control") or case.get("arrival_comparison"):
        control = case.get("matched_control") or case.get("arrival_comparison")
        if (root / "training" / control / "result.json").is_file():
            summary["arrival_mmd"] = evaluate_arrivals(root, case, source, results)
            if manifest := cfg.get("sampling_manifest"):
                paths = {
                    "Financial1": root / "inputs/Financial1.spc.bz2",
                    "K5Cloud-v0": root.parent / "llgan-inputs/k5cloud-part001-volume0-full.csv.gz",
                    "Systor-LUN1": root.parent / "llgan-systor-lun-sensitivity/inputs/LUN1-first1000000.csv.gz",
                }
                development_end = read_json(Path(manifest))["development_end_record"]
                reference = (paths[case["dataset"]], development_end, cfg["generate"])
                summary["arrival_holdout"] = {
                    "interval": [development_end + 1, cfg["generate"]],
                    "mmd": evaluate_arrivals(root, case, source, results, reference),
                }
    if stage not in ("confirm", "baseline"):
        return summary
    replay = results / "replay"
    if not (replay / "result.json").is_file():
        binary = source / "btreplay-latency/btreplay"
        rows = cache_rows if stage == "baseline" or sampled_systor else 60000
        execute([sys.executable, "-Bu", str(source / "accurate_btreplay.py"), "--input", str(input_path),
                 "--run", str(trace), "--executable", str(binary), "--file-mib", "1024",
                 "--records", str(rows), "--repetitions", "6", "--timeout", "120",
                 "--real-control", "--drop-empty-real", "--instrumented", "--output", str(replay)],
                results / "btreplay.log")
    if stage == "confirm" and sampled_systor:
        suffix = results / "replay-independent-aligned"
        start = read_json(Path(cfg["sampling_manifest"]))["development_end_record"]
        if not (suffix / "result.json").is_file():
            execute([sys.executable, "-Bu", str(source / "accurate_btreplay.py"), "--input", str(input_path),
                     "--run", str(trace), "--executable", str(source / "btreplay-latency/btreplay"),
                     "--file-mib", "1024", "--records", str(cache_rows - start), "--repetitions", "6",
                     "--real-start-record", str(start), "--generated-start-record", str(start),
                     "--timeout", "120", "--real-control", "--drop-empty-real",
                     "--instrumented", "--output", str(suffix)], results / "btreplay-independent.log")
        independent = read_json(suffix / "result.json")
        summary["independent_replay"] = {
            "records": independent["replay_records"],
            "generated_record_interval_1based": independent["generated_record_interval_1based"],
            "aio": {label: data["internal_completion"] for label, data in independent["comparisons"].items()},
        }
    result = read_json(replay / "result.json")
    synthetic = result["comparisons"]["generated"]
    control = result["comparisons"]["real-control"]
    summary.update(wall_iops_error_pct=100 * synthetic["iops_relative_error"],
                   aio_iops_error_pct=100 * synthetic["internal_completion"]["iops_relative_error"],
                   real_control_aio_pct=100 * control["internal_completion"]["iops_relative_error"],
                   iops_reference_pct=100 * target, backend=result["backend_filesystem"])
    ratio = synthetic["median_iops"] / result["real_median_iops"]
    summary["wall_time_agreement_pct"] = 100 * min(ratio, 1 / ratio)
    summary["replay_counts"] = {
        name: read_json(replay / name / "input.json") for name in ("real", "generated", "real-control")
    }
    summary["observed_aio_latency_bins_pct"] = {}
    for label, entries in result["reports"].items():
        if all("observed_aio_latency_bin_counts" in entry for entry in entries):
            bins = [sum(counts) for counts in zip(*(entry["observed_aio_latency_bin_counts"]
                                                  for entry in entries))]
            summary["observed_aio_latency_bins_pct"][label] = [100 * count / sum(bins) for count in bins]
    return summary


def run(root):
    targets = read_json(root / "source/paper_targets.json")["llgan"]["workload_iops_error"]
    extra_path, system_path = root / "extra_cases.json", root / "systems.json"
    systems = read_json(system_path, {})
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    while not stopping:
        status = read_json(root / "status.json", {})
        cases = status.get("cases", [])
        extra = {entry["id"]: entry for entry in read_json(extra_path, [])}
        before = len(extra)
        queue_cpu_diagnostics(root, extra)
        queue_arrival_gap_models(cases, extra)
        queue_sorted_systor_arrival_pair(cases, extra)
        queue_systor_hour_candidates(root, cases, extra)
        queue_cuda_arrival_controls(root, cases, extra)
        queue_sampled_arrival_models(root, cases, extra)
        candidate_inputs(root, extra)
        queue_update_ratio_cases(cases, extra)
        queue_gan_comparators(cases, extra)
        queue_generator_initialization(cases, extra)
        queue_discriminator_feedback(cases, extra)
        queue_oltp_parameter_sweep(cases, extra)
        queue_confirmations(cases, extra)
        queue_diagnostic_confirmations(cases, extra)
        if len(extra) != before:
            publish(extra_path, list(extra.values()))
        pending = [case for case in cases if case["state"] == "scored" and
                   (case["id"] not in systems or "File exists" in systems[case["id"]].get("error", "")
                    or ((independent := systems[case["id"]].get("independent_replay"))
                        and "generated_record_interval_1based" not in independent)
                    or (("arrival_mmd" not in systems[case["id"]]
                         or (case["config"].get("sampling_manifest")
                             and "arrival_holdout" not in systems[case["id"]]))
                        and (control := case.get("matched_control") or case.get("arrival_comparison"))
                        and (root / "training" / control / "result.json").is_file()
                        and "error" not in systems[case["id"]]))]
        if pending and available_ram() >= 2400:
            case = pending[0]
            key = case["id"]
            try:
                systems[key] = evaluate(root, case, targets[FAMILIES[case["dataset"]]])
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                message = str(exc)
                if isinstance(exc, FileExistsError):
                    message = "An unfinished result directory needs inspection: " + str(exc.filename)
                systems[key] = {"stage": case["stage"], "error": message}
            publish(system_path, systems)
            print(json.dumps({key: systems[key]}, ensure_ascii=False), flush=True)
        time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
