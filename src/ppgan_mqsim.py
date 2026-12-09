"""Replay real MSR windows and generated PPGAN counts in MQSim."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

from ppgan_trace_input import msr


REUSE_GAPS_SECONDS = np.array([0.01, 0.1, 1.0, 10.0, 150.0])


def with_repeats(selection, source, observed, event_time, rng):
    """Tie consecutive addresses in a chunk using its training-day repeat rates."""
    rank = np.argsort(event_time[selection], kind="stable")
    gaps = np.diff(event_time[selection][rank])
    buckets = np.searchsorted(REUSE_GAPS_SECONDS, gaps)
    repeat = rng.random(len(gaps)) < observed[buckets]
    starts = np.maximum.accumulate(np.r_[0, np.where(repeat, 0, np.arange(1, len(rank)))])
    source[rank] = source[rank[starts]]
    return source


def training_burst_templates(raw, chunk_bytes, train_days, slot_seconds, chunks=None):
    time, op, address, size = raw
    keep = time < train_days * 86400
    time, op, address, size = (column[keep] for column in (time, op, address, size))
    key = address // chunk_bytes * 2 + op
    slot = (time // slot_seconds).astype(np.int64)
    order = np.lexsort((time, slot, key))
    changes = np.flatnonzero((key[order][1:] != key[order][:-1]) |
                             (slot[order][1:] != slot[order][:-1])) + 1
    templates = {}
    joint_slots = {}
    for indices in np.split(order, changes):
        if len(indices):
            first = indices[0]
            templates.setdefault(key[first], []).append(indices)
            if chunks is not None:
                joint_slots[slot[first], key[first]] = indices
    for templates_in_chunk in templates.values():
        templates_in_chunk.sort(key=len)
    lengths = {group: np.array([len(rows) for rows in profiles])
               for group, profiles in templates.items()}
    joint_profile = None
    if chunks is not None:
        if np.any(key >= 2 * chunks):
            raise ValueError("training address outside the generated grid")
        nslots = int(slot.max()) + 1
        count = np.bincount(slot * (2 * chunks) + key, minlength=nslots * (2 * chunks))
        profile = np.sqrt(count.reshape(nslots, 2 * chunks).astype(np.float32))
        norm = np.linalg.norm(profile, axis=1, keepdims=True)
        joint_profile = (profile / np.maximum(norm, 1), joint_slots)
    return time % slot_seconds, address, size, templates, lengths, joint_profile


def apply_training_bursts(bursts, op, chunk, slot, slot_seconds, address, size, time, rng,
                          counts=None, diagnostics=None, *, neighbor_rng=None, chunk_bytes=None,
                          neighbor_timing=True, history_weight=0.):
    source_time, source_address, source_size, templates, lengths, joint = bursts
    joint_choices = None
    if joint is not None:
        profile, source_cells = joint
        target_profile = np.sqrt(counts.transpose(2, 1, 0).reshape(counts.shape[2], -1).astype(np.float32))
        # Each target interval shares a reference interval across address chunks
        # and operation types. Square-root counts temper dominant hot chunks.
        similarities = target_profile @ profile.T
        if history_weight:
            previous = similarities[:-1, :-1].copy()
            valid = (np.arange(1, profile.shape[0]) % (86400 // slot_seconds)) != 0
            similarities[1:, 1:] += history_weight * previous * valid
        joint_choices = np.argmax(similarities, axis=1)
        if diagnostics is not None:
            diagnostics.update(training_slots_used=len(np.unique(joint_choices[np.any(target_profile, axis=1)])),
                               shared_template_requests=0, per_cell_fallback_requests=0,
                               uniform_fallback_requests=0)
            if neighbor_rng is not None:
                diagnostics.update(neighbor_template_requests=0, neighbor_boundary_adjustments=0,
                                   neighbor_unfittable_requests=0)
    if neighbor_rng is not None:
        supported = {operation: np.array(sorted(group // 2 for group in templates if group % 2 == operation),
                                         dtype=np.int64) for operation in (0, 1)}
    key = chunk * 2 + op
    order = np.lexsort((slot, key))
    changes = np.flatnonzero((key[order][1:] != key[order][:-1]) |
                             (slot[order][1:] != slot[order][:-1])) + 1
    for target in np.split(order, changes):
        label = key[target[0]]
        source_label = label
        sample_rng = rng
        if label not in templates:
            if neighbor_rng is not None and len(supported[label % 2]):
                candidates = supported[label % 2]
                position = candidates.searchsorted(label // 2)
                adjacent = candidates[max(0, position - 1):position + 1]
                nearest = adjacent[np.argmin(np.abs(adjacent - label // 2))]
                source_label = 2 * nearest + label % 2
                sample_rng = neighbor_rng
            else:
                if diagnostics is not None and joint is not None:
                    diagnostics["uniform_fallback_requests"] += len(target)
                continue
        shifted = source_label != label
        template = None if joint is None or shifted else source_cells.get((joint_choices[slot[target[0]]], label))
        if template is None:
            lengths_in_chunk = lengths[source_label]
            position = int(np.searchsorted(lengths_in_chunk, len(target)))
            choices = slice(max(0, position - 2), min(len(lengths_in_chunk), position + 2))
            template = templates[source_label][int(sample_rng.integers(choices.start, choices.stop))]
            if diagnostics is not None and joint is not None and not shifted:
                diagnostics["per_cell_fallback_requests"] += len(target)
        elif diagnostics is not None:
            diagnostics["shared_template_requests"] += len(target)
        repeats = (len(target) + len(template) - 1) // len(template)
        for block_no, block in enumerate(np.array_split(target, repeats)):
            start = sample_rng.integers(len(template) - len(block) + 1)
            rows = template[start:start + len(block)]
            relative = (block_no * slot_seconds + source_time[rows]) / repeats
            if shifted:
                fits = source_size[rows] <= chunk_bytes
                block, rows, relative = block[fits], rows[fits], relative[fits]
                offsets = source_address[rows] % chunk_bytes
                limit = chunk_bytes - source_size[rows]
                # To fit a crossing request, move its start back by whole sectors.
                adjusted = offsets - np.maximum((offsets - limit + 511) // 512, 0) * 512
                adjusted = np.maximum(adjusted, 0)
                if diagnostics is not None:
                    diagnostics["neighbor_unfittable_requests"] += int((~fits).sum())
                    diagnostics["uniform_fallback_requests"] += int((~fits).sum())
                    diagnostics["neighbor_template_requests"] += len(block)
                    diagnostics["neighbor_boundary_adjustments"] += int((adjusted != offsets).sum())
                address[block] = chunk[block] * chunk_bytes + adjusted
            else:
                address[block] = source_address[rows]
            if not shifted or neighbor_timing:
                time[block] = slot[block] * slot_seconds + relative
            size[block] = source_size[rows]


def trace_from_grid(counts, chunk_bytes, slot_seconds, rng, max_events, within_chunk=None, bursts=None,
                    diagnostics=None, *, neighbor_rng=None, neighbor_timing=True, history_weight=0.):
    operation, chunk, slot = np.nonzero(counts)
    weights = counts[operation, chunk, slot].astype(np.int64)
    total = int(weights.sum())
    if total == 0:
        raise ValueError("empty synthetic window")
    if max_events and total > max_events:
        indices = rng.choice(total, max_events, replace=False)
        locations = np.searchsorted(np.cumsum(weights), indices, side="right")
    else:
        locations = np.repeat(np.arange(len(weights)), weights)
    operation, chunk, slot = (column[locations] for column in (operation, chunk, slot))
    size_bytes = 4096
    addr = chunk * chunk_bytes + rng.integers(0, (chunk_bytes - size_bytes) // 512 + 1,
                                             size=len(chunk)) * 512
    sizes = np.full(len(chunk), size_bytes)
    reuse = None if within_chunk is None else within_chunk[3]
    event_time = None if reuse is None else slot * slot_seconds + rng.random(len(slot)) * slot_seconds
    if within_chunk is not None:
        addresses, lengths = within_chunk[1:3]
        # Groups retain the generated channel and chunk. Only the finer-scale
        # address and request size are sampled from training requests.
        for key in np.unique(chunk * 2 + operation):
            selection = np.flatnonzero(chunk * 2 + operation == key)
            index = within_chunk[0].get(key)
            if index is not None:
                source = rng.choice(index, size=len(selection), replace=True)
                if reuse is not None and len(selection) > 1:
                    source = with_repeats(selection, source, reuse[key], event_time, rng)
                addr[selection], sizes[selection] = addresses[source], lengths[source]
    if event_time is None:
        event_time = slot * slot_seconds + rng.random(len(slot)) * slot_seconds
    if bursts is not None:
        apply_training_bursts(bursts, operation, chunk, slot, slot_seconds, addr, sizes, event_time, rng,
                              counts, diagnostics, neighbor_rng=neighbor_rng, chunk_bytes=chunk_bytes,
                              neighbor_timing=neighbor_timing, history_weight=history_weight)
    return event_time, operation, addr, sizes, total


def train_address_profile(raw, chunk_bytes, train_days, estimate_reuse=False):
    time, operation, addresses, lengths = raw
    keep = time < train_days * 86400
    addresses, lengths = addresses[keep], lengths[keep]
    groups = (addresses // chunk_bytes) * 2 + operation[keep]
    labels, count = np.unique(groups, return_counts=True)
    order = np.argsort(groups, kind="stable")
    indices = dict(zip(labels, np.split(order, np.cumsum(count)[:-1])))
    reuse = None
    if estimate_reuse:
        times = time[keep]
        reuse = {}
        for key, group in indices.items():
            group = group[np.argsort(times[group], kind="stable")]
            buckets = np.searchsorted(REUSE_GAPS_SECONDS, np.diff(times[group]))
            same_address = addresses[group][1:] == addresses[group][:-1]
            total = np.bincount(buckets, minlength=len(REUSE_GAPS_SECONDS) + 1)
            hits = np.bincount(buckets, weights=same_address, minlength=len(total))
            reuse[key] = hits / np.maximum(1, total)
    return indices, addresses, lengths, reuse


def real_window(raw, day, slot, slots, slot_seconds, rng, max_events):
    t, op, address, size = raw
    start = day * 86400 + slot * slot_seconds
    chosen = np.flatnonzero((t >= start) & (t < start + slots * slot_seconds))
    total = len(chosen)
    if max_events and total > max_events:
        chosen = rng.choice(chosen, max_events, replace=False)
    return t[chosen] - start, op[chosen], address[chosen], size[chosen], total


def build_xml(simulator, directory, occupancy, capacity_gib):
    ssd = ET.parse(simulator / "ssdconfig.xml")
    device = ssd.find("Device_Parameter_Set")
    settings = {"Enabled_Preconditioning": "true", "Overprovisioning_Ratio": "0.1",
                "Data_Cache_Capacity": str(2 * 2**30)}
    for key, value in settings.items():
        device.find(key).text = value
    blocks = device.find("Flash_Parameter_Set/Block_No_Per_Plane")
    if capacity_gib != 512:
        blocks.text = str(int(blocks.text) * capacity_gib // 512)
    ssd.write(directory / "ssd.xml", encoding="us-ascii", xml_declaration=True)
    upstream_workload = ET.parse(simulator / "workload.xml")
    flow = upstream_workload.find(".//IO_Flow_Parameter_Set_Trace_Based")
    flow.find("File_Path").text = "requests.trace"
    flow.find("Initial_Occupancy_Percentage").text = str(occupancy)
    scenario = ET.SubElement(root := ET.Element("MQSim_IO_Scenarios"), "IO_Scenario")
    scenario.append(flow)
    ET.ElementTree(root).write(directory / "workload.xml", encoding="us-ascii", xml_declaration=True)
    return settings


def run_trace(trace, simulator, directory, occupancy, capacity_gib, timeout,
              minimum_completion_fraction, reuse_finished, *, verify_existing=False):
    time, op, address, size, original_rows = trace
    order = np.argsort(time, kind="stable")
    if not len(order):
        raise ValueError("empty trace selected")
    address, size = address[order], size[order]
    ns = np.rint((time[order] - time[order[0]]) * 1e9).astype(np.int64)
    length = (size + address % 512 + 511) // 512
    data = np.column_stack((ns, np.zeros(len(ns), dtype=np.int64), address // 512, length, 1 - op[order]))
    command = [str(simulator / "MQSim"), "-i", "ssd.xml", "-w", "workload.xml"]
    requests_path, log_path = directory / "requests.trace", directory / "mqsim.log"
    if verify_existing and not (directory / "result.json").is_file():
        raise FileNotFoundError(f"missing real replay result in {directory}")
    if reuse_finished and directory.exists():
        log = log_path.read_text(errors="replace")
        if "Simulation complete" not in log or not np.array_equal(np.loadtxt(requests_path, dtype=np.int64), data):
            raise ValueError(f"saved MQSim run is incomplete or uses different requests: {directory}")
        device = ET.parse(directory / "ssd.xml").find("Device_Parameter_Set")
        flow = ET.parse(directory / "workload.xml").find(".//IO_Flow_Parameter_Set_Trace_Based")
        default_count = int(ET.parse(simulator / "ssdconfig.xml").findtext(
            ".//Flash_Parameter_Set/Block_No_Per_Plane"))
        saved_count = int(device.findtext("Flash_Parameter_Set/Block_No_Per_Plane"))
        if int(flow.findtext("Initial_Occupancy_Percentage")) != occupancy or saved_count != default_count * capacity_gib // 512:
            raise ValueError(f"saved MQSim device differs from the requested configuration: {directory}")
        settings = {key: device.findtext(key) for key in
                    ("Enabled_Preconditioning", "Overprovisioning_Ratio", "Data_Cache_Capacity")}
    else:
        directory.mkdir(parents=True, exist_ok=False)
        np.savetxt(requests_path, data, fmt="%d")
        settings = build_xml(simulator, directory, occupancy, capacity_gib)
        with log_path.open("wb") as log_file:
            subprocess.run(command, cwd=directory, stdin=subprocess.DEVNULL, stdout=log_file,
                           stderr=subprocess.STDOUT, timeout=timeout, check=True)
        log = log_path.read_text(errors="replace")
    hit_match = re.findall(r"MEASURED_WRITE_CACHE (\d+) (\d+)", log)
    if len(hit_match) != 1:
        raise ValueError(f"expected one cache report, got {hit_match} in {directory}")
    hits, write_pages = map(int, hit_match[0])
    latency = np.fromfile(directory / "nvme-completions.bin", dtype="<u8").reshape(-1, 2)
    fraction = len(latency) / len(data)
    accepted = minimum_completion_fraction <= fraction <= 1
    response, end_to_end = latency.T / 1000
    probabilities = [.5, .9, .99]
    result = {"requests": len(latency), "issued_requests": len(data), "requests_before_limit": original_rows,
              "completion_fraction": fraction, "accepted": accepted,
              "write_fraction": float(op.mean()), "write_hits": hits, "tested_write_pages": write_pages,
              "write_hit_ratio": hits / write_pages if write_pages else None,
              "device_response_time_us_p50_p90_p99": np.quantile(response, probabilities).tolist() if len(latency) else None,
              "host_end_to_end_us_p50_p90_p99": np.quantile(end_to_end, probabilities).tolist() if len(latency) else None,
              "settings": settings, "initial_occupancy_pct": occupancy,
              "raw_capacity_gib": capacity_gib, "command": command,
              "simulator_binary_sha256": hashlib.sha256((simulator / "MQSim").read_bytes()).hexdigest()}
    removals = re.findall(r"^MEASURED_WRITE_CACHE_REMOVALS (\d+) (\d+)$", log, re.MULTILINE)
    if removals:
        if len(removals) != 1:
            raise ValueError(f"ambiguous cache removal report in {directory}")
        capacity_evictions, flash_removals = map(int, removals[0])
        result.update(write_cache_capacity_evictions=capacity_evictions,
                      write_cache_flash_completion_removals=flash_removals)
    result_path = directory / "result.json"
    if verify_existing:
        previous = json.loads(result_path.read_text())
        if previous != result:
            raise ValueError(f"saved MQSim results differ from verified replay: {directory}")
    else:
        result_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not accepted:
        raise ValueError(f"MQSim completion fraction {fraction:.6f} outside acceptance for {directory}")
    return result


def run(args):
    setup = json.loads((args.run / "result.json").read_text())
    config = setup["config"]
    slots, chunk_bytes, seconds = setup["shape"][-1], setup["chunk_bytes"], config["slot_seconds"]
    slot_start = args.slot_start
    slot_stop = slots if args.slot_stop is None else args.slot_stop
    if not 0 <= slot_start < slot_stop <= slots:
        raise ValueError("slot bounds must select a nonempty slice within the saved sample")
    with np.load(args.run / "samples.npz", allow_pickle=False) as samples:
        fake = samples["generated_counts"]
        locations = samples["heldout_day_and_slot"]
    real = msr(args.input)
    train_days = config["days"] - config["holdout"]
    profile = None
    bursts = None
    if args.address_profile in ("train", "train-repeat"):
        profile = train_address_profile(real, chunk_bytes, train_days, args.address_profile == "train-repeat")
    if args.address_profile == "train-bursts":
        bursts = training_burst_templates(real, chunk_bytes, train_days, seconds)
    use_neighbors = args.address_profile in ("train-joint-neighbors", "train-joint-neighbor-addresses")
    neighbor_timing = args.address_profile == "train-joint-neighbors"
    history_weight = {"train-joint-history-half": 0.5, "train-joint-history-one": 1.0}.get(args.address_profile, 0.)
    if args.address_profile == "train-joint-slots" or use_neighbors or history_weight:
        bursts = training_burst_templates(real, chunk_bytes, train_days, seconds, fake.shape[-2])
    stop = args.sample_offset + args.samples
    if stop > min(len(fake), len(locations)):
        raise ValueError("requested too many paired windows")
    results = []
    for row in range(args.sample_offset, stop):
        day, slot = map(int, locations[row])
        rng = np.random.default_rng(args.seed + row)
        slot += slot_start
        raw = real_window(real, day, slot, slot_stop - slot_start, seconds, rng, args.max_events)
        diagnostics = {}
        neighbor_rng = np.random.default_rng([args.seed, row, 1]) if use_neighbors else None
        generated = trace_from_grid(fake[row, :, :, slot_start:slot_stop], chunk_bytes, seconds, rng,
                                    args.max_events, profile, bursts,
                                    diagnostics, neighbor_rng=neighbor_rng, neighbor_timing=neighbor_timing,
                                    history_weight=history_weight)
        base = args.output / f"window-{row+1:02}"
        protocol = (args.initial_occupancy, args.capacity_gib, args.timeout,
                    args.minimum_completion_fraction, args.reuse_finished)
        if args.real_replays:
            directory = args.real_replays / f"window-{row+1:02}" / "real"
            rp = run_trace(raw, args.mqsim, directory, *protocol[:-1], True, verify_existing=True)
            rp["replayed_requests_source"] = str(directory)
        else:
            rp = run_trace(raw, args.mqsim, base / "real", *protocol)
        fp = run_trace(generated, args.mqsim, base / "generated", *protocol)
        hit_gap = None if rp["write_hit_ratio"] is None or fp["write_hit_ratio"] is None else (
            abs(rp["write_hit_ratio"] - fp["write_hit_ratio"]))
        report = {"day_zero_based": day, "start_slot": slot,
                  "real": rp, "generated": fp, "write_hit_gap": hit_gap}
        if slot_start or slot_stop != slots:
            report["stop_slot_exclusive"] = slot + slot_stop - slot_start
        if diagnostics:
            categories = ("shared_template_requests", "per_cell_fallback_requests", "uniform_fallback_requests",
                          "neighbor_template_requests")
            if sum(diagnostics.get(key, 0) for key in categories) != len(generated[0]):
                raise ValueError("joint-slot diagnostics do not account for all generated requests")
            report["joint_slot_decoding"] = diagnostics
        results.append(report)
        print(json.dumps(report), flush=True)
    result = {"sample_count": len(results), "sample_offset_zero_based": args.sample_offset, "seed": args.seed,
              "source": str(args.run), "input": str(args.input), "max_events_per_trace": args.max_events,
              "minimum_completion_fraction": args.minimum_completion_fraction,
              "generated_address_profile": args.address_profile,
              "real_replays": str(args.real_replays) if args.real_replays else None,
              "repeat_gap_seconds": REUSE_GAPS_SECONDS.tolist() if args.address_profile == "train-repeat" else None,
              "paper_equivalence": "MQSim with write-cache pages measured on lookup. "
              "Real windows retain offsets, timing and size. Synthetic counts use uniform addresses "
              "and times within the cell and fixed 4 KiB requests with the uniform profile. "
              "With the train profile, addresses and sizes are sampled from the matching chunk and operation "
              "in the training days when available. The train-repeat profile also estimates exact address repetition "
              "by inter-request gap within each operation and chunk using the same training days. "
              "The train-bursts profile draws contiguous training subsequences from similarly sized cells, "
              "preserving fine-grained request timing, addresses and lengths within each subsequence. "
              "The train-joint-slots profile uses the active training slot with the highest cosine "
              "similarity of square-root cell counts, sharing the slot across chunks and operations, "
              "and falls back to train-bursts for missing cells. "
              "The train-joint-neighbors profile fills unsupported cells with bursts translated from the "
              "nearest chunk with the same operation, using a separate random stream. "
              "The train-joint-neighbor-addresses profile keeps the original uniform timing for those "
              "unsupported cells while using the same translated addresses and sizes. "
              "Event cap, when set, thins each window.",
              "results": results}
    (args.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "input", "mqsim", "output"):
        p.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--sample-offset", type=int, default=0)
    p.add_argument("--slot-start", type=int, default=0, help="First relative slot in the saved sample")
    p.add_argument("--slot-stop", type=int, help="Exclusive last relative slot in the saved sample")
    p.add_argument("--max-events", type=int, default=0)
    p.add_argument("--initial-occupancy", type=int, default=100)
    p.add_argument("--capacity-gib", type=int, default=512, choices=(32, 64, 128, 256, 512))
    p.add_argument("--address-profile", choices=("uniform", "train", "train-repeat", "train-bursts",
                                                 "train-joint-slots", "train-joint-neighbors",
                                                 "train-joint-neighbor-addresses", "train-joint-history-half",
                                                 "train-joint-history-one"),
                   default="uniform")
    p.add_argument("--real-replays", type=lambda value: Path(value).resolve(),
                   help="Verify and reuse real subdirectories from an earlier experiment.")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--minimum-completion-fraction", type=float, default=1.0)
    p.add_argument("--reuse-finished", action="store_true")
    args = p.parse_args()
    if (args.samples < 1 or min(args.max_events, args.sample_offset) < 0 or not 0 <= args.initial_occupancy <= 100
            or not 0 < args.minimum_completion_fraction <= 1 or (args.output / "result.json").exists()):
        p.error("invalid sample count, event cap or occupancy")
    run(args)
