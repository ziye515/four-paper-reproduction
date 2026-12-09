"""CPU replay controls and fixed-noise scoring for the shared-GPU PPGAN run."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from run_ppgan_parallel import available_ram, publish, read_json

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

SLOT = 150
CHUNK = 8_000_000
WINDOWS = [(5, 80), (6, 80)]
REPLAY_SEEDS = (20261204, 20261205, 20261206)
PAPER_HITS = {"wdev": 81, "hm": 47, "usr": 43, "proj": 53}


def setup(args):
    from ppgan_attribution_mqsim import build, replay
    sim = args.root / "mqsim-dense"
    if args.mode == "cpu":
        build(args.prior.parent / "deps/MQSim-dense-precondition", sim, args.root / "logs/mqsim-build.log")
    else:
        while not (args.root / "micro.json").exists():
            if read_json(args.root / "status.json", {}).get("cpu_exit") not in (None, 0):
                raise RuntimeError("MQSim build or measurement validation failed")
            time.sleep(2)
    return sim, replay


def sanity(root):
    import torch
    from ppgan import GrowG, GrowD, HistD, count_matching

    torch.set_num_threads(2)
    torch.manual_seed(1729)
    counts = np.arange(32)
    cap = np.log1p(counts.max())
    encoded = np.rint(np.log1p(counts) * 255 / cap) / 255
    if not np.array_equal(np.rint(np.expm1(encoded * cap)), counts):
        raise AssertionError("low-count codebook did not round trip")
    sample_counts = np.array([0, 1, 4, 10, 64, 256, 1024, 2196])
    real_cap = np.log1p(2196)
    decoded = np.rint(np.expm1(np.rint(np.log1p(sample_counts) * 255 / real_cap) * real_cap / 255))
    target = torch.zeros((1, 2, 8, 8))
    target[0, 0, 1:4, 1:4] = .48
    target[0, 1, 4:7, 4:7] = .78
    latent = torch.rand((1, 16)) * 2 - 1
    results = {}
    for head in ("sparse", "relu"):
        torch.manual_seed(1729)
        generator = GrowG((8, 8), 16, 16, 1, head)
        opt = torch.optim.Adam(generator.parameters(), lr=.003)
        initial = float((generator(latent, 0, 1) - target).square().mean().detach())
        grad = []
        for step in range(301):
            opt.zero_grad()
            output = generator(latent, 0, 1)
            loss = (output - target).square().mean()
            loss.backward()
            if step == 0:
                grad = generator.out[0].weight.grad.flatten(1).norm(dim=1).tolist()
            opt.step()
            if step == 150:
                checkpoint = root / f"sanity-{head}.pt"
                torch.save(dict(g=generator.state_dict(), optimizer=opt.state_dict(),
                                random=torch.get_rng_state()), checkpoint)
                saved = torch.load(checkpoint, weights_only=True)
                other = GrowG((8, 8), 16, 16, 1, head)
                other_opt = torch.optim.Adam(other.parameters(), lr=.003)
                other.load_state_dict(saved["g"])
                other_opt.load_state_dict(saved["optimizer"])
                torch.set_rng_state(saved["random"])
                if not torch.equal(generator(latent, 0, 1), other(latent, 0, 1)):
                    raise AssertionError("checkpoint output mismatch")
                for branch, optimizer in ((generator, opt), (other, other_opt)):
                    optimizer.zero_grad()
                    (branch(latent, 0, 1) - target).square().mean().backward()
                    optimizer.step()
                if not all(torch.equal(a, b) for a, b in zip(generator.parameters(), other.parameters())):
                    raise AssertionError("optimizer resume changed the next step")
        final = float((generator(latent, 0, 1) - target).square().mean().detach())
        results[head] = dict(initial_mse=initial, final_mse=final, channel_grad_norms=grad)

    adversarial = {}
    for seed in (1729, 2718, 31415):
        torch.manual_seed(seed)
        generator = GrowG((8, 8), 16, 16, 1, "sparse")
        pixel = GrowD((8, 8), 16, 1)
        histogram = HistD(32, 16, False, True)
        gopt = torch.optim.Adam(generator.parameters(), lr=.001)
        dopt = torch.optim.Adam(list(pixel.parameters()) + list(histogram.parameters()), lr=.001)
        real = torch.cat([target, torch.roll(target, 1, -1)] * 2)
        probe = torch.rand((4, 16)) * 2 - 1
        for step in range(257):
            noise = torch.rand((4, 16)) * 2 - 1
            if step in (0, 256):
                with torch.no_grad():
                    values = torch.expm1(generator(probe, 0, 1) * cap)
                    masses = values.sum(dim=(0, 2, 3)).tolist()
                    locations = values.mean(dim=0)
                    reference = torch.expm1(real * cap).mean(dim=0)
                    error = float((locations - reference).abs().mean())
                adversarial.setdefault(seed, []).append(dict(step=step, mass=masses, spatial_mae=error))
            if step == 256:
                break
            dopt.zero_grad()
            fake = generator(noise, 0, 1).detach()
            dr, df = pixel(real, 0, 1), pixel(fake, 0, 1)
            F = torch.nn.functional
            mix = torch.rand(4, 1, 1, 1)
            mixed = (mix * real + (1 - mix) * fake).requires_grad_()
            grad, = torch.autograd.grad(pixel(mixed, 0, 1).sum(), mixed, create_graph=True)
            penalty = 10 * (grad.flatten(1).norm(dim=1) - 1).square().mean()
            (F.softplus(-dr).mean() / 2 + F.softplus(df).mean() / 2 + df.mean() - dr.mean()
             + F.softplus(-histogram(real)).mean() / 2 + F.softplus(histogram(fake)).mean() / 2
             + penalty).backward()
            dopt.step()
            gopt.zero_grad()
            fake = generator(noise, 0, 1)
            df = pixel(fake, 0, 1)
            (F.softplus(-df).mean() - df.mean() + F.softplus(-histogram(fake)).mean()
             + 2 * count_matching(real, fake, cap)).backward()
            gopt.step()
    publish(root / "sanity.json", dict(passed=all(np.isfinite(r["final_mse"]) for r in results.values())
            and results["sparse"]["final_mse"] < results["sparse"]["initial_mse"] * .1,
            supervised=results, tiny_adversarial=adversarial,
            quantization=dict(counts=sample_counts.tolist(), decoded=decoded.tolist())))


def collect(args, jobs, filename):
    report = args.root / filename
    rows = read_json(report, {})
    for key, _ in jobs:
        rows.setdefault(key, dict(state="queued"))
    publish(report, rows)
    pending = [(key, action) for key, action in jobs if rows[key]["state"] not in ("done", "empty", "collapse")]
    running = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        while pending or running:
            for key, task in list(running.items()):
                if task.done():
                    try:
                        rows[key] = task.result()
                    except Exception as exc:
                        rows[key] = dict(state="failed", error=str(exc))
                        print(key, repr(exc), flush=True)
                    del running[key]
                    publish(report, rows)
            if pending and not running:
                key, action = pending.pop(0)
                rows[key] = dict(state="running")
                running[key] = pool.submit(action)
                publish(report, rows)
            if pending or running:
                time.sleep(1)


def filetime_offset(path, anchor):
    with gzip.open(path, "rt") as source:
        stamp = int(next(source).split(",", 1)[0])
    return (stamp - anchor) / 10_000_000


def real_jobs(args, sim, replay):
    from ppgan_trace_input import msr
    unix_filetime = 116444736000000000
    origin = filetime_offset(args.prior / "inputs/wdev_0.csv.gz", unix_filetime)
    midnight = (int(origin) // 86400 + 1) * 86400
    midnight_ticks = unix_filetime + midnight * 10_000_000
    jobs = []
    profiles = {}
    for volume in ("wdev_0", "wdev_1", "wdev_2", "wdev_3", "hm_0", "usr_0", "proj_0"):
        path = args.prior / "inputs" / (volume + ".csv.gz")
        if not path.is_file():
            path = args.prior.parent / "ppgan-extra-volumes" / (volume + ".csv.gz")
        time_axis, op, addr, size = msr(path)
        time_axis = time_axis + filetime_offset(path, midnight_ticks)
        # The chronological first five days are only used to characterize each candidate.
        eligible = (time_axis >= 0) & (time_axis < 5 * 86400)
        chunks, frequency = np.unique(addr[eligible & (op == 1)] // CHUNK, return_counts=True)
        hottest = np.argsort(-frequency, kind="stable")[:20]
        profiles[volume] = dict(file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                train_requests=int(eligible.sum()),
                                train_write_pct=float(100 * op[eligible].mean()) if eligible.any() else None,
                                hot_write_chunks=[dict(chunk=int(chunks[i]), requests=int(frequency[i]))
                                                  for i in hottest],
                                write_grid=[])
        for day in range(5):
            daily = eligible & (op == 1) & (time_axis >= day * 86400) & (time_axis < (day + 1) * 86400)
            pair = np.column_stack((addr[daily] // CHUNK, ((time_axis[daily] - day * 86400) / SLOT).astype(int)))
            active, total = np.unique(pair, axis=0, return_counts=True)
            profiles[volume]["write_grid"].append(
                np.column_stack((active, total)).astype(int).tolist())

        def capture(start, stop, prefix, folder, volume=volume, time_axis=time_axis, op=op, addr=addr, size=size):
            selected = (time_axis >= start - prefix) & (time_axis < stop)
            events = (time_axis[selected] - (start - prefix), op[selected], addr[selected], size[selected])
            result = replay(events, prefix, stop - start + prefix, sim, folder)
            return {**result, "volume": volume, "start_utc": midnight + start,
                    "prefix_seconds": prefix, "paper_hit_pct": PAPER_HITS[volume.split("_")[0]],
                    "write_request_pct": 100 * result["writes"] / result["issued"] if result["issued"] else None}

        if volume in ("wdev_1", "wdev_3"):
            label = f"real/{volume}/full-week/cold"
            folder = args.root / "replays" / label
            jobs.append((label, lambda capture=capture, folder=folder: capture(-86400, 7 * 86400, 0, folder)))
        for day in (1, 3, 5):
            start = day * 86400 + 8 * 3600
            key = f"real/{volume}/utc-day-{day}"
            for prefix in ((0, 7200) if day in (3, 5) and volume in ("wdev_0", "wdev_2", "hm_0") else (0,)):
                label = key + ("/warm" if prefix else "/cold")
                folder = args.root / "replays" / label
                jobs.append((label, lambda start=start, prefix=prefix, folder=folder, capture=capture:
                             capture(start, start + 8 * 3600, prefix, folder)))
    publish(args.root / "volume-profiles.json", profiles)
    return jobs


def replay_probe(args, sim, replay):
    t = np.array([0, .000001, .000010, .000020, 1.])
    events = (t, np.ones(len(t), dtype=int),
              np.array([8192, 16384, 8192, 8192 + 4096, 8192]),
              np.array([4096, 4096, 4096, 8192, 4096]))
    warm = replay(events, .000005, 2, sim, args.root / "micro-warm")
    cold_events = tuple(column[2:] for column in events)
    cold = replay(cold_events, .000005, 2, sim, args.root / "micro-cold")
    if (warm["issued"], warm["completed"], warm["pages"], warm["hits"],
            warm["any_page_hit"], warm["all_pages_hit"]) != (3, 3, 4, 4, 3, 3):
        raise AssertionError(warm)
    if (cold["issued"], cold["completed"], cold["pages"], cold["hits"],
            cold["any_page_hit"], cold["all_pages_hit"]) != (3, 3, 4, 1, 1, 0):
        raise AssertionError(cold)
    publish(args.root / "micro.json", dict(cold=cold, warm=warm))


def serialized_replay(args, replay):
    def run(*values):
        with (args.root / "replay.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            marker = args.root / "cpu-turn"
            try:
                started = time.monotonic()
                while available_ram() < 3450:
                    if time.monotonic() - started > 15:
                        marker.touch()
                    time.sleep(2)
                result = replay(*values)
            finally:
                marker.unlink(missing_ok=True)
            return result
    return run


def synthetic_jobs(args, sim, replay):
    from ppgan import grid
    from ppgan_calibrate import probabilities
    from ppgan_mqsim import trace_from_grid, training_burst_templates
    from ppgan_trace_input import msr
    raw = msr(args.prior / "inputs/wdev_0-first-16384MB.npz")
    counts, _, _ = grid(*raw, 256, SLOT, 2048, 7, CHUNK, True)
    templates = training_burst_templates(raw, CHUNK, 5, SLOT, 2048)
    saved = np.load(args.prior / "training/wdev_0-8mb-grid-address-profile-1.0/samples.npz")
    scores = saved["generated_normalized"][2:4]
    profile = np.log1p(counts[:5].mean(axis=(0, 3)))
    profile = np.stack([probabilities(column) for column in profile])
    jobs = []
    for i, (day, slot) in enumerate(WINDOWS):
        histogram = counts[2 + i, :, :, 80:336]
        desired = np.sort(histogram.reshape(2, -1), axis=1)
        length_source = counts[day, :, :, slot:slot+256]
        start = 86400 * day + SLOT * slot
        selected = (raw[0] >= start) & (raw[0] < start + SLOT * 256)
        original = (raw[0][selected] - start, *(column[selected] for column in raw[1:]))
        key = f"decode/day-{day}/raw-requests"
        jobs.append((key, lambda key=key, events=original:
                     replay(events, 0, SLOT * 256, sim, args.root / "replays" / key)))
        for seed in REPLAY_SEEDS:
            order_rng = np.random.default_rng(seed)
            ranks = np.stack([probabilities(values.ravel() + order_rng.random(values.size) * 1e-8)
                              .reshape(2048, 256) for values in scores[i]])
            for name, altered in (
                ("model-order", ranks),
                ("shuffle-time", np.stack([column[np.arange(2048)[:, None],
                                                   np.argsort(order_rng.random(column.shape), axis=1)]
                                            for column in ranks])),
                ("shuffle-address", np.stack([np.take_along_axis(column,
                                                   np.argsort(order_rng.random(column.shape), axis=0), axis=0)
                                               for column in ranks])),
                ("shuffle-both", np.stack([order_rng.permutation(column.ravel()).reshape(column.shape)
                                            for column in ranks])),
                ("real-counts", None),
            ):
                def run(altered=altered, label=f"decode/day-{day}/seed-{seed}/{name}", seed=seed,
                        desired=desired, length_source=length_source):
                    sample = length_source.copy() if altered is None else np.empty_like(altered, dtype=np.int64)
                    if altered is not None:
                        for ch in range(2):
                            order = np.argsort(altered[ch] + .75 * profile[ch, :, None], axis=None)
                            sample[ch].ravel()[order] = desired[ch]
                    events = trace_from_grid(sample, CHUNK, SLOT, np.random.default_rng(seed), 0, bursts=templates)
                    if altered is not None:
                        # Keep the request-length multiset fixed by operation, rank matched
                        # to decoder lengths to preserve the association when possible.
                        times, operation, address, size, _ = events
                        size = size.copy()
                        for ch in range(2):
                            selected = np.flatnonzero(operation == ch)
                            train_size = np.sort(raw[3][(raw[0] < 5 * 86400) & (raw[1] == ch)])
                            ith = ((np.arange(len(selected)) + .5) * len(train_size) / len(selected)).astype(int)
                            size[selected[np.argsort(size[selected], kind="stable")]] = train_size[ith]
                        events = times, operation, address, size, len(times)
                    return replay(events[:4], 0, SLOT * 256, sim, args.root / "replays" / label)
                jobs.append((f"decode/day-{day}/seed-{seed}/{name}", run))
    return jobs


def score(args):
    import torch
    from scipy.stats import ks_2samp
    from ppgan import GrowG, grid
    from ppgan_mqsim import trace_from_grid, training_burst_templates
    from ppgan_trace_input import msr
    from run_ppgan_attribution import matrix, TERMINAL

    torch.set_num_threads(2)
    sim, replay = setup(args)
    replay = serialized_replay(args, replay)
    raw = msr(args.prior / "inputs/wdev_0-first-16384MB.npz")
    counts, _, _ = grid(*raw, 256, SLOT, 2048, 7, CHUNK, True)
    templates = training_burst_templates(raw, CHUNK, 5, SLOT, 2048)
    latent = torch.rand((4, 128), generator=torch.Generator().manual_seed(1204)) * 2 - 1
    report = args.root / "scores.json"
    results = read_json(report, {})
    while True:
        status = read_json(args.root / "status.json", {})
        for job in matrix(args.prior):
            key = job["id"]
            if key in results:
                continue
            path = args.root / "training" / key
            meta = read_json(path / "result.json")
            if not meta or available_ram() < 3750:
                continue
            cfg = meta["config"]
            gen = GrowG((32, 4), 16, 128, 7, cfg["head"])
            gen.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True)["generator"])
            with torch.inference_mode():
                generated = np.rint(np.expm1(np.concatenate([
                    gen(z, 6, 1).numpy().astype(np.float64) for z in latent.split(1)
                ]) * meta["train_log_cap"])).astype(np.int64)
            rows = []
            for i, (day, slot) in enumerate(WINDOWS):
                real = counts[day, :, :, slot:slot+256]
                sample = generated[2*i:2*i+2].sum(axis=(0, 2, 3))
                image = generated[2*i]
                pos = image[1][image[1] > 0]
                reference = real[1][real[1] > 0]
                features = dict(day=day, simulated_requests=int(image.sum()),
                                write_pct=100 * int(sample[1]) / int(sample.sum()) if sample.sum() else None,
                                real_write_pct=100 * int(real[1].sum()) / int(real.sum()),
                                positive_write_ks=float(ks_2samp(pos, reference).statistic) if len(pos) else None)
                if not image.sum():
                    rows.append(dict(features, state="collapse"))
                    continue
                if image.sum() > 2_000_000:
                    rows.append(dict(features, state="failed", error="Unstable raw request count exceeds two million"))
                    continue
                try:
                    events = trace_from_grid(image, CHUNK, SLOT, np.random.default_rng(20261204), 0,
                                             bursts=templates)
                    measured = replay(events[:4], 0, SLOT * 256, sim, args.root / "scores" / key / str(day))
                    rows.append({**features, **measured})
                except Exception as exc:
                    rows.append(dict(features, state="failed", error=str(exc)))
            results[key] = rows
            publish(report, results)
            print(key, [(r["day"], r.get("hit_pct")) for r in rows], flush=True)
        states = status.get("training", [])
        if states and all(row["state"] in TERMINAL for row in states) and all(
                row["id"] in results for row in states if row["state"] == "done"):
            return
        time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "cpu":
        if not read_json(args.root / "sanity.json", {}).get("passed"):
            try:
                sanity(args.root)
            except Exception as exc:
                publish(args.root / "sanity.json", dict(passed=False, error=str(exc)))
                raise
        sim, replay = setup(args)
        replay = serialized_replay(args, replay)
        if not (args.root / "micro.json").is_file():
            replay_probe(args, sim, replay)
        jobs = real_jobs(args, sim, replay) + synthetic_jobs(args, sim, replay)
        collect(args, jobs, "replays.json")
    else:
        score(args)
