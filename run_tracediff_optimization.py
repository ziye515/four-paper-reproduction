"""Paired prxy_0 ablations with successive stages and one frozen test."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import signal
import sys

from run_tracediff_bf16_matrix import checkpoint_files, evaluate, publish_status, train_all
from run_tracediff_progressive import DEFAULT_CONFIG, PROJECT, command, dump_json, read_json, sha256


SEEDS = (3407, 3408)
METHODS = {
    "A": {"ema_decay": 0.999},
    "B": {},
    "C": {"relative_address": 1},
    "D": {"temporal_weight": 0.25},
    "E": {},
}
FALLBACK = {"size-aux": {"sampled_size_weight": 0.25}}
TARGET_METRICS = {
    "A-ema": ("size_accuracy", "mae_log_start", "wd_log_lba_jump", "acf_error"),
    "B": ("size_accuracy",),
    "C": ("mae_log_start", "wd_log_lba_jump"),
    "D": ("acf_error",),
    "E": ("acf_error",),
    "size-aux": ("size_accuracy",),
}


def rank(rows):
    n = len(rows)
    return (-sum(row["within_10pct"] for row in rows) / n,
            -sum(row["within_5pct"] for row in rows) / n,
            sum(row["shortfall"] for row in rows) / n)


def result_rows(reports, name):
    return [reports[f"{name}-{seed}"] for seed in SEEDS]


def improvement(baseline, candidate, keys):
    previous, current = (read_json(Path(row["acceptance"]))["metrics"] for row in (baseline, candidate))
    return max((current[key]["mean"] - previous[key]["mean"]) if key == "size_accuracy"
               else (previous[key]["mean"] - current[key]["mean"]) / max(previous[key]["mean"], 1e-12)
               for key in keys)


def stage_report(output, stage, rows, advanced):
    print(f"STAGE {stage}: {len(rows)} evaluations, advancing {advanced}", flush=True)
    for label, row in rows.items():
        a = row["sequential_address"]
        metrics = read_json(Path(row["acceptance"]))["metrics"]
        print(f"{label} raw {row['strict']}/{row['within_5pct']}/{row['within_10pct']} adjusted "
              f"{a['strict']}/{a['within_5pct']}/{a['within_10pct']} "
              f"size {metrics['size_accuracy']['mean']:.2%} "
              f"start {metrics['mae_log_start']['mean']:.4f} ACF {metrics['acf_error']['mean']:.4f}", flush=True)
    dump_json(output / f"stage-{stage}.json", {"evaluations": rows, "advanced": advanced})


def run(args):
    root = args.root.resolve()
    output = args.output.resolve()
    data = root / "tracediff-author-r2/prxy_0/data"
    prior = root / "tracediff-prxy-bf16-105/C"
    state = {"phase": "audit", "training": {}}
    publish_status(output, state)
    with (output / "python-path.txt").open("w") as stream:
        stream.write(os.environ.get("PYTHONPATH", ""))
    sys.path.insert(0, str(PROJECT / "src"))
    from tracediff_diagnostics import run as diagnose
    metadata = read_json(prior / "train/discretizers_metadata.json")
    checkpoint = prior / "train/checkpoint_epoch_104.pth"
    baseline_digest = sha256(checkpoint)
    diagnostics = output / "diagnostics"
    if not (diagnostics / "audit.json").is_file():
        diagnose(data, prior / "ddim-50", metadata, diagnostics)
    corrected_input = output / "train-iat-normalization"
    corrected_input.mkdir(exist_ok=True)
    for item in data.iterdir():
        if item.name != "normalization_stats.json":
            link = corrected_input / item.name
            if not link.exists():
                link.symlink_to(item)
    audit = read_json(diagnostics / "normalization-audit.json")
    stats = read_json(data / "normalization_stats.json")
    stats["max_time"] = audit["train"]["max_iat"]
    stats["max_time_fitted_on"] = "maximum within-segment inter-arrival ticks from train_idx only"
    dump_json(corrected_input / "normalization_stats.json", stats)
    def input_for(method):
        return corrected_input if method == "E" else data
    benchmark = read_json(output / "benchmark.json")
    options = [(int(n), row) for n, row in benchmark.items()
               if not row["stop"] and all(job["rc"] == 0 for job in row["jobs"])
               and row["min_available_ram_mib"] >= 1200 and row["min_free_mib"] >= 1000]
    if not options:
        raise RuntimeError("no valid concurrency benchmark")
    fastest = max(row["median_windows_per_min"] or 0 for _, row in options)
    parallel = min(n for n, row in options if (row["median_windows_per_min"] or 0) >= .95 * fastest)
    print(f"Using {parallel} concurrent trainers based on measured throughput and available memory.", flush=True)
    paper = read_json(PROJECT / "configs/paper_targets.json")["tracediff"]
    target = list(zip(paper["ordered_metric_names"], paper["directions"], paper["prxy_0"], strict=True))
    config = read_json(DEFAULT_CONFIG)
    generate = dict(config["generate"], ddim_eta=0, sample_steps=50)
    train = dict(config["train"], data_root=data, amp=1, amp_dtype="bf16", history_layers=2, dit_depth=12,
                 schedule_epochs=105, save_every_n_epochs=1, adjacent_batches=1, num_workers=0)
    protocol = {"prior_checkpoint_sha256": baseline_digest, "parallel": parallel,
                "splits": {s: sha256(data / f"{s}_idx.txt") for s in ("train", "val", "test")},
                "seeds": list(SEEDS), "fixed_train": {**train, "data_root": str(data)},
                "methods": METHODS, "fallback": FALLBACK, "generate": generate, "target": target,
                "time_normalization_comparison": {"old": audit["saved"]["max_time"], "train_max": stats["max_time"]},
                "selection": "raw 10% count, raw 5% count, relative shortfall; fixed seed 3407 for historical test"}
    if (output / "protocol.json").exists() and read_json(output / "protocol.json") != json.loads(json.dumps(protocol)):
        raise ValueError("protocol changed for an existing run")
    dump_json(output / "protocol.json", protocol)
    # Short observed-history diagnostic uses the fixed validation split only.
    history_output = diagnostics / "observed-history"
    history_output.mkdir(exist_ok=True)
    if not (history_output / "generate/summary.json").exists():
        # The existing command helper emits key-value arguments. This option is a flag.
        import subprocess
        options = dict(generate, data_root=data, resume=checkpoint, save_dir=history_output/"generate",
                       test_idx="val_idx.txt", use_all_test_cases=0, num_test_cases=3, gen_length=400)
        argv = [sys.executable, "-B", "-m", "Trace.DiffusionModels.generate_structured_diffusion", "--observed_history"]
        for key, value in options.items():
            argv.extend((f"--{key}", str(value)))
        from run_tracediff_progressive import UPSTREAM
        with (history_output / "generate.log").open("wb") as f:
            subprocess.run(argv, cwd=UPSTREAM, stdout=f, stderr=subprocess.STDOUT, check=True)
    free_output = diagnostics / "free-history"
    free_result = evaluate(free_output, checkpoint, data, dict(generate, gen_length=400), target, "validation", 3)
    observed_report = history_output / "metrics.json"
    if not observed_report.exists():
        command(history_output, "metrics", [str(PROJECT / "src/tracediff_evaluate.py"), str(data),
                str(history_output / "generate")], {"iat-unit":"seconds", "address-unit":"sectors512",
                "output":observed_report, "index":"val_idx.txt"})
    observed = read_json(observed_report)
    free = read_json(Path(free_result["acceptance"]))
    if [row["test_index"] for row in observed["cases"]] != free["cases"]:
        raise ValueError("observed/free history diagnostic used different segments")
    print("HISTORY", json.dumps({k: [observed["aggregate"][k]["mean"], free["metrics"][k]["mean"]]
                                 for k in ("size_accuracy", "mae_log_start", "acf_error")}), flush=True)

    active = list(METHODS)
    for epoch, count, length in ((30, 3, 400), (60, 6, 1000), (105, 6, 1000)):
        completed_stage = output / f"stage-{epoch}.json"
        if completed_stage.is_file():
            active = read_json(completed_stage)["advanced"]
            continue
        trial_options = {}
        for name in active:
            for seed in SEEDS:
                options = dict((METHODS | FALLBACK)[name], random_seed=seed, epoch_sampling_seed=seed,
                               data_root=input_for(name))
                if name == "B":
                    options["size_weights"] = diagnostics / "size-weights.json"
                trial_options[f"{name}-{seed}"] = options
        state.update(phase=f"train-{epoch}", training={key: {"status": "waiting", "epochs": 0} for key in trial_options})
        publish_status(output, state)
        train_all(output / "trials", dict(train, epochs=epoch), state, parallel,
                  trials=trial_options, epochs=epoch, keep_epochs=(30, 60, 105))
        state.update(phase=f"validate-{epoch}", evaluation_completed=0)
        publish_status(output, state)
        names = active + ["A-ema"]
        tasks = [(name, seed) for name in names for seed in SEEDS]
        rows = {}
        def score_trial(item):
            name, seed = item
            trial = "A" if name == "A-ema" else name
            checkpoint = output / "trials" / f"{trial}-{seed}" / "train" / f"checkpoint_epoch_{epoch-1}.pth"
            folder = output / "scores" / f"epoch-{epoch}" / f"{name}-{seed}"
            return evaluate(folder, checkpoint, input_for(name),
                            dict(generate, gen_length=length, use_ema=int(name == "A-ema")), target,
                            "validation", count)
        # Evaluate in pairs so launch gaps are overlapped on the same GPU.
        with ThreadPoolExecutor(max_workers=2) as pool:
            for (name, seed), result in zip(tasks, pool.map(score_trial, tasks), strict=True):
                if rows and next(iter(rows.values()))["cases"] != result["cases"]:
                    raise ValueError("stage scored different validation segments")
                rows[f"{name}-{seed}"] = result
                state["evaluation_completed"] = len(rows)
                publish_status(output, state)
        ranked = sorted((name for name in active if name != "A"), key=lambda name: rank(result_rows(rows, name)))
        if epoch == 30:
            # Give pairwise improvement a chance even if it has fewer threshold passes in a short rollout.
            ranked.sort(key=lambda name: (
                -sum(improvement(rows[f"A-{seed}"], rows[f"{name}-{seed}"], TARGET_METRICS[name]) >=
                     (.03 if name == "B" else .15) for seed in SEEDS),
                rank(result_rows(rows, name))))
            active = ["A", *ranked[:2]]
            if not any(all(improvement(rows[f"A-{seed}"], rows[f"{name}-{seed}"], TARGET_METRICS[name]) >=
                           (.03 if name == "B" else .15) for seed in SEEDS) for name in ranked):
                active[-1] = "size-aux"
                print("No variant reached its improvement threshold in both seeds; adding the size-only denoising loss.", flush=True)
        elif epoch == 60:
            active = ["A", *ranked[:1]]
        stage_report(output, epoch, rows, active)

    state["phase"] = "validation-18"
    publish_status(output, state)
    contenders = list(dict.fromkeys(["A", "A-ema", *active[1:]]))
    pairs = {}
    def score_final(item):
        name, seed = item
        trial = "A" if name == "A-ema" else name
        final = output / "trials" / f"{trial}-{seed}" / "train/checkpoint_epoch_104.pth"
        return evaluate(output / "scores/final-validation" / f"{name}-{seed}",
                        final, input_for(name), dict(generate, use_ema=int(name == "A-ema")), target, "validation", 0)

    tasks = [(name, seed) for name in contenders for seed in SEEDS]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for (name, seed), result in zip(tasks, pool.map(score_final, tasks), strict=True):
            pairs[f"{name}-{seed}"] = result
    chosen = min(contenders, key=lambda name: rank(result_rows(pairs, name)))
    stage_report(output, "validation-18", pairs, [chosen])
    trial = "A" if chosen == "A-ema" else chosen
    final = output / "trials" / f"{trial}-{SEEDS[0]}" / "train/checkpoint_epoch_104.pth"
    frozen = {"variant": chosen, "seed": SEEDS[0], "checkpoint_sha256": sha256(final),
              "use_ema": int(chosen == "A-ema"), "ddim_steps": 50}
    dump_json(output / "frozen.json", frozen)
    state["phase"] = "independent-test"
    publish_status(output, state)
    test = evaluate(output / "test", final, input_for(chosen), dict(generate, use_ema=frozen["use_ema"]), target, "test", 0)
    if sha256(checkpoint) != baseline_digest:
        raise ValueError("the preserved checkpoint changed")
    dump_json(output / "result.json", {"winner": frozen, "test": test, "validation": pairs})
    state.update(phase="complete", result=str(output / "result.json"))
    publish_status(output, state)
    print("COMPLETE", json.dumps({"winner": frozen, "test": test}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "trials").mkdir(exist_ok=True)
    os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with (args.output / "scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except BaseException as error:
            state = read_json(args.output / "status.json")
            state.update(phase="error", error=str(error))
            publish_status(args.output, state)
            raise
