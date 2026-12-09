"""Train-only calibration of GAN outputs with conditional empirical quantiles."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from accurate import read_trace, source_indices, split_trace


def remap(output, idx, values):
    order = idx[np.argsort(output[idx], kind="stable")]
    support = np.sort(values)
    quantile = (np.arange(len(order)) + 0.5) / len(order)
    output[order] = support[np.floor(quantile * len(support)).astype(int)]


def interpolate_offsets(offsets, targets, observed, rng):
    """Interpolate the empirical address distribution while preserving its alignment."""
    support = np.sort(np.rint(observed).astype(np.int64))
    if len(support) == 1 or support[0] == support[-1]:
        offsets[targets] = support[0]
        return
    alignment = int(np.gcd.reduce(np.diff(support)))
    shuffled = rng.permutation(targets)
    ordered = shuffled[np.argsort(offsets[shuffled], kind="stable")]
    quantile = (np.arange(len(ordered)) + 0.5) / len(ordered)
    address = np.interp(quantile * len(support) - 0.5, np.arange(len(support)), support)
    offsets[ordered] = np.rint((address - support[0]) / alignment) * alignment + support[0]


def restore_hot_offsets(data, targets, observed, offset, size, minimum_count, rng):
    """Restore missing address frequencies for repeated requests of the same size."""
    target_sizes = data[targets, size]
    observed_sizes = observed[:, size]
    for length in np.intersect1d(target_sizes, observed_sizes):
        selected = targets[target_sizes == length]
        source = observed[observed_sizes == length, offset]
        addresses, counts = np.unique(source, return_counts=True)
        repeated = counts >= minimum_count
        if not repeated.any():
            continue
        addresses = addresses[repeated]
        desired = np.rint(counts[repeated] * len(selected) / len(source)).astype(int)
        current = data[selected, offset]
        present, frequency = np.unique(current, return_counts=True)
        count_by_address = dict(zip(present, frequency))
        missing = [max(0, count - count_by_address.get(address, 0))
                   for address, count in zip(addresses, desired)]
        replacements = np.repeat(addresses, missing)
        available = selected[~np.isin(current, addresses)]
        if len(replacements) > len(available):
            replacements = rng.choice(replacements, len(available), replace=False)
        destination = rng.choice(available, len(replacements), replace=False)
        data[destination, offset] = replacements


def training_time_gaps(source, cfg, timestamp):
    """Use adjacent fitted requests, excluding gaps that cross held-out rows."""
    indices = np.arange(len(source))
    fitted, _ = split_trace(indices[:, None], cfg)
    fitted = fitted[:, 0]
    adjacent = np.diff(fitted) == 1
    gaps = np.diff(source[fitted, timestamp])[adjacent]
    if not len(gaps) or np.any(gaps < 0):
        raise ValueError("time-gap calibration requires time-ordered adjacent training requests")
    return gaps


def remap_time_gaps(data, timestamp, training_gaps, blend=1., preserve_span=False):
    if len(data) < 2:
        return
    order = np.argsort(data[:, timestamp], kind="stable")
    clock = data[order, timestamp]
    gaps = np.diff(clock)
    fitted = gaps.copy()
    remap(fitted, np.arange(len(gaps)), training_gaps)
    if preserve_span:
        fitted_span = fitted.sum()
        original_span = clock[-1] - clock[0]
        if fitted_span:
            fitted *= original_span / fitted_span
        else:
            fitted = gaps
    gaps = blend * fitted + (1 - blend) * gaps
    # Keep a strict order when the source has simultaneous arrivals. The
    # minimum increment at this timestamp is below the replay resolution.
    mapped = clock[0] + np.r_[0., np.cumsum(gaps)]
    for index in range(1, len(mapped)):
        if mapped[index] <= mapped[index - 1]:
            mapped[index] = np.nextafter(mapped[index - 1], np.inf)
    data[order, timestamp] = mapped


def project_address_size(generated, observed):
    """Restore observed address/size combinations in rank coordinates."""
    from scipy.spatial import cKDTree

    support = np.sort(observed, axis=0)

    def ranks(pairs):
        coordinates = np.empty_like(pairs, dtype=np.float64)
        for column in range(pairs.shape[1]):
            lower = np.searchsorted(support[:, column], pairs[:, column], side="left")
            upper = np.searchsorted(support[:, column], pairs[:, column], side="right")
            coordinates[:, column] = (lower + upper) / (2 * len(support))
        return coordinates

    tree = cKDTree(ranks(observed))
    _, neighbors = tree.query(ranks(generated))
    return observed[neighbors]


def remap_phase_profiles(data, target, reference, timestamp, pair, boundaries):
    """Fit address and size within training epochs separated by idle periods."""
    offset, size = pair
    target_phase = np.searchsorted(boundaries, data[target, timestamp])
    reference_phase = np.searchsorted(boundaries, reference[:, timestamp])
    for phase in np.unique(target_phase):
        ids = target[target_phase == phase]
        local = reference[reference_phase == phase]
        if not len(local):
            local = reference
        remap(data[:, size], ids, local[:, size])
        for length in np.unique(data[ids, size]):
            matches = ids[data[ids, size] == length]
            remap(data[:, offset], matches, local[local[:, size] == length, offset])


def sector_run_mask(trace, columns, address_unit=1):
    timestamp, opcode, offset, size = (trace[:, column] for column in columns)
    opcode = np.rint(opcode)
    address = np.rint(offset).astype(np.int64) * address_unit
    start = address // 512
    end = (address + np.rint(size).astype(np.int64) + 511) // 512
    eligible = (np.diff(timestamp) <= .01) & (opcode[1:] == opcode[:-1])
    return eligible, start, end


def link_sector_runs(data, target, training, fields, rng, model, address_unit=1, training_indices=None):
    """Generate forward-contiguous runs at the trained same-op transition rates."""
    cols = [fields.index(name) for name in ("timestamp", "opcode", "offset", "size")]
    timestamp, opcode, offset, size = cols
    order = np.argsort(training[:, timestamp], kind="stable")
    training = training[order]
    eligible, start, end = sector_run_mask(training, cols, address_unit)
    if training_indices is not None:
        eligible &= np.diff(training_indices[order]) == 1
    contiguous = eligible & (start[1:] == end[:-1])
    prior = np.r_[False, contiguous[:-1]]
    probabilities = np.zeros((2, 2))
    for op in (0, 1):
        sample = eligible & (training[1:, opcode] == op)
        if sample.any():
            probabilities[op] = contiguous[sample].mean()
        if model == "markov":
            for state in (0, 1):
                transitions = sample & (prior == state)
                if transitions.any():
                    probabilities[op, state] = contiguous[transitions].mean()
    target = target[np.argsort(data[target, timestamp], kind="stable")]
    requested = data[target]
    eligible, _, _ = sector_run_mask(requested, cols, address_unit)
    operations = np.rint(requested[1:, opcode]).astype(np.int64)
    draws = rng.random(len(eligible))
    if model == "markov":
        connected = np.zeros(len(eligible), dtype=bool)
        previous_index, state = -2, 0
        for index in np.flatnonzero(eligible):
            state = int(draws[index] < probabilities[operations[index], state if index == previous_index + 1 else 0])
            connected[index] = state
            previous_index = index
        links = np.flatnonzero(connected)
    else:
        links = np.flatnonzero(eligible & (draws < probabilities[operations, 0]))
    base = np.rint(requested[:, offset]).astype(np.int64) * address_unit
    lengths = np.rint(requested[:, size]).astype(np.int64)
    residues = base % 512
    sectors = (residues + lengths + 511) // 512
    for index in links:
        base[index + 1] = (base[index] // 512 + sectors[index]) * 512 + residues[index + 1]
    data[target, offset] = base // address_unit
    return {op: row.tolist() if model == "markov" else float(row[0])
            for op, row in enumerate(probabilities)}


def calibrate_block(data, train, fields, args, rng, phase_boundaries, contiguous_rates, train_indices=None):
    opcode, timestamp = (fields.index(name) for name in ('opcode', 'timestamp'))
    ident = next(fields.index(name) for name in ('unit', 'volume', 'lun') if name in fields)
    pair = [fields.index(name) for name in ('offset', 'size')]
    if args.volume_mix or args.volume_only:
        # Randomize the order within each generated unit before rank mapping.
        # Otherwise ties would select reassigned requests by their row number.
        remap(data[:, ident], rng.permutation(len(data)), train[:, ident])
        if args.volume_only:
            return
    for order in np.unique(data[:, ident]):
        target_ids = np.flatnonzero(data[:, ident] == order)
        in_volume = train[:, ident] == order
        real = train[in_volume]
        if not len(real):
            continue
        if args.sector_runs_only:
            address_unit = 512 if "unit" in fields else 1
            indices = train_indices[in_volume] if train_indices is not None else None
            contiguous_rates[str(int(order))] = link_sector_runs(
                data, target_ids, real, fields, rng, args.sector_run_model, address_unit, indices)
            continue
        if args.interpolate_offsets_only or args.hot_offsets_only:
            address, size = pair
            operations = np.rint(data[target_ids, opcode])
            for op in (0, 1):
                target = target_ids[operations == op]
                observed = real[real[:, opcode] == op]
                if not len(target) or not len(observed):
                    continue
                if args.hot_offsets_only:
                    restore_hot_offsets(data, target, observed, address, size, args.hot_offsets_only, rng)
                else:
                    interpolate_offsets(data[:, address], target, observed[:, address], rng)
            continue
        if args.size_only:
            size = pair[1]
            operations = np.rint(data[target_ids, opcode])
            for op in (0, 1):
                target = target_ids[operations == op]
                observed = real[real[:, opcode] == op, size]
                if len(target) and len(observed):
                    remap(data[:, size], target, observed)
            continue
        desired_writes = round(real[:, opcode].mean() * len(target_ids))
        write_ids = target_ids[data[target_ids, opcode] == 1]
        gap = desired_writes - len(write_ids)
        if gap:
            candidates = target_ids[data[target_ids, opcode] == 0] if gap > 0 else write_ids
            data[rng.choice(candidates, abs(gap), replace=False), opcode] = int(gap > 0)
        for op in (0, 1):
            target = target_ids[data[target_ids, opcode] == op]
            observed = real[real[:, opcode] == op]
            if not len(target) or not len(observed):
                continue
            for column in range(len(fields)):
                if column not in (opcode, ident) and (not args.volume_mix or column in pair):
                    remap(data[:, column], target, observed[:, column])
            if args.joint_address_size:
                indices = np.ix_(target, pair)
                data[indices] = project_address_size(data[indices], observed[:, pair])
            if args.address_given_size:
                # The size rank mapping above defines the size marginal. Condition
                # address mapping on those sizes so that it cannot perturb it.
                offset, size = pair
                for length in np.unique(data[target, size]):
                    matches = target[data[target, size] == length]
                    remap(data[:, offset], matches, observed[observed[:, size] == length, offset])
            if args.phase_idle_seconds:
                remap_phase_profiles(data, target, observed, timestamp, pair, phase_boundaries[str(int(order))])
        if args.sector_runs:
            contiguous_rates[str(int(order))] = link_sector_runs(data, target_ids, real, fields, rng,
                                                                args.sector_run_model)


def calibrate(args):
    result = json.loads((args.run / "result.json").read_text())
    cfg = SimpleNamespace(**result["config"])
    if args.sector_runs and cfg.schema != "systor":
        raise ValueError("contiguous-run calibration currently expects Systor byte offsets")
    source, fields, ids = read_trace(args.input, cfg.schema, cfg.records)
    source_hash = hashlib.sha256(source.astype("<f8").tobytes()).hexdigest()
    if source_hash != result["input_prefix_f64le_sha256"]:
        raise ValueError("input does not match the recorded generator source")
    train, _ = split_trace(source, cfg)
    train_indices = None
    manifest = args.sampling_manifest or getattr(cfg, "sampling_manifest", None)
    if manifest and args.sector_runs_only:
        fitted, _ = split_trace(source_indices(len(source), manifest), cfg)
        train_indices = fitted[:, 0]
    with np.load(args.run / "trace.npz", allow_pickle=False) as trace:
        raw = trace["generated"]
        if trace["fields"].tolist() != list(fields):
            raise ValueError("unexpected generator trace schema")
    data = raw.copy()
    rng = np.random.default_rng(args.seed)
    opcode = fields.index("opcode")
    ident = next(fields.index(name) for name in ("unit", "volume", "lun") if name in fields)
    timestamp = fields.index("timestamp")
    phase_boundaries = {}
    contiguous_rates = {}
    operations = data[:, opcode]
    rounded = np.rint(operations)
    if not np.allclose(operations, rounded, atol=1e-6) or not np.isin(rounded, (0, 1)).all():
        raise ValueError("generated trace contains an invalid operation label")
    offsets_only = args.sector_runs_only or args.interpolate_offsets_only or args.hot_offsets_only
    if not (args.size_only or offsets_only or args.time_gaps_only or args.volume_only):
        data[:, opcode] = rounded
    if args.time_gaps_only:
        fitted_gaps = training_time_gaps(source, cfg, timestamp)
        removed_gaps = np.empty(0, dtype=fitted_gaps.dtype)
        if args.exclude_idle_gaps_above is not None:
            idle = fitted_gaps > args.exclude_idle_gaps_above
            removed_gaps = fitted_gaps[idle]
            fitted_gaps = fitted_gaps[~idle]
            if not len(fitted_gaps):
                raise ValueError("the idle gap threshold excluded all fitted gaps")
    if args.phase_idle_seconds:
        for order in np.unique(train[:, ident]):
            clock = np.sort(train[train[:, ident] == order, timestamp])
            gaps = np.flatnonzero(np.diff(clock) >= args.phase_idle_seconds)
            bounds = clock[gaps] + (clock[gaps + 1] - clock[gaps]) / 2
            phase_boundaries[str(int(order))] = bounds.tolist()
    block_records = args.calibration_block_records or len(data)
    for start in range(0, len(data), block_records):
        block = data[start:start + block_records]
        if args.time_gaps_only:
            remap_time_gaps(block, timestamp, fitted_gaps, args.time_gap_blend, args.preserve_time_span)
        else:
            calibrate_block(block, train, fields, args, rng, phase_boundaries, contiguous_rates, train_indices)
    previous_calibration = result.get("calibration")
    single_field = next((column for enabled, column in (
        (args.size_only, fields.index("size")),
        (offsets_only, fields.index("offset")),
        (args.time_gaps_only, timestamp),
        (args.volume_only, ident),
    ) if enabled), None)
    if single_field is not None:
        if any(not np.array_equal(data[:, column], raw[:, column])
               for column in range(len(fields)) if column != single_field):
            raise ValueError("single-field calibration changed another request field")
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "trace.npz", generated=data, fields=fields, id_values=ids,
                        timestamp_order=np.argsort(data[:, fields.index("timestamp")], kind="stable"))
    result["calibration"] = {"protocol": "For each generated volume, match training opcode frequency. "
                                        "Rank-map each numerical field to training support conditional on volume and opcode.",
                             "source_run": str(args.run), "input": str(args.input), "seed": args.seed,
                             "joint_address_size": args.joint_address_size,
                             "address_given_size": args.address_given_size}
    if args.size_only:
        result["previous_calibration"] = previous_calibration
        result["calibration"].update(
            protocol="Rank-map size to fitted training sizes conditional on volume and opcode.",
            size_only=True)
    if args.time_gaps_only:
        result["previous_calibration"] = previous_calibration
        result["calibration"].update(
            protocol="Rank-map inter-arrival gaps in timestamp order using adjacent training records.",
            time_gaps_only=True, training_gap_count=len(fitted_gaps),
            time_gap_blend=args.time_gap_blend, preserve_time_span=args.preserve_time_span)
        if args.exclude_idle_gaps_above is not None:
            result["calibration"].update(
                exclude_idle_gaps_above_seconds=args.exclude_idle_gaps_above,
                excluded_training_gaps=len(removed_gaps),
                excluded_training_gap_seconds=float(removed_gaps.sum()))
    if args.volume_mix:
        if not np.array_equal(data[:, timestamp], raw[:, timestamp]):
            raise ValueError("volume mix calibration changed request timestamps")
        result["previous_calibration"] = previous_calibration
        result["calibration"].update(
            protocol="Match the training volume mixture, then match operation frequencies per volume "
                     "and map offsets and sizes conditional on volume and operation. Preserve timestamps.",
            volume_mix=True)
    if args.volume_only:
        result["previous_calibration"] = previous_calibration
        result["calibration"].update(
            protocol="Match the training volume mixture using generated volume ranks. "
                     "Shuffle ties and preserve all other fields.",
            volume_only=True)
    if args.joint_address_size:
        result["calibration"]["protocol"] += (
            " Project each generated offset and size to its nearest joint training pair in rank coordinates.")
    if args.address_given_size:
        result["calibration"]["protocol"] += (
            " Rank-map the generated offset again conditional on its mapped size, retaining the size marginal.")
    if args.interpolate_offsets_only:
        result["previous_calibration"] = previous_calibration
        result["calibration"].update(
            protocol="Interpolate the training address quantiles for each volume and operation. "
                     "Preserve address alignment and all other generated fields.",
            interpolate_offsets_only=True)
    if args.hot_offsets_only:
        result["previous_calibration"] = previous_calibration
        offset = fields.index("offset")
        result["calibration"].update(
            protocol="Restore missing occurrences of repeated training addresses at the same volume, "
                     "operation and size, preserving every other generated field.",
            hot_offset_minimum_count=args.hot_offsets_only,
            changed_offsets=int(np.count_nonzero(raw[:, offset] != data[:, offset])))
    if args.phase_idle_seconds:
        result["calibration"].update(phase_idle_seconds=args.phase_idle_seconds,
                                     training_phase_boundary_timestamps=phase_boundaries)
        result["calibration"]["protocol"] += (
            " Detect idle gaps using training timestamps by volume. Within each phase, match size "
            "conditional on opcode, then match offset conditional on opcode and mapped size.")
    if args.calibration_block_records:
        result["calibration"]["block_records"] = args.calibration_block_records
        result["calibration"]["protocol"] += (
            " Calibrate consecutive output blocks independently before timestamp sorting.")
    if args.sector_runs or args.sector_runs_only:
        if args.sector_runs_only:
            result["previous_calibration"] = previous_calibration
            result["calibration"].update(
                protocol="Calibrate only generated offsets using fitted sector-run transition rates.",
                sector_runs_only=True, offset_unit_bytes=512 if cfg.schema == "spc" else 1)
        result["calibration"].update(sector_run_training_rates=contiguous_rates, sector_run_max_gap_seconds=.01)
        result["calibration"]["sector_run_model"] = args.sector_run_model
        if train_indices is not None:
            result["calibration"]["sector_run_sampling_manifest"] = str(manifest)
        result["calibration"]["protocol"] += (
            " Link eligible adjacent same-op requests to the previous end sector at training-estimated rates.")
    result["generated_before_calibration"] = result.pop("generated")
    result.pop("final_mmd2_linear", None)
    result["generated"] = {"records": len(data), "write_fraction": float(data[:, opcode].mean()),
                           "mean_size_bytes": float(data[:, fields.index("size")].mean())}
    (args.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["generated"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "run", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=6947)
    p.add_argument("--calibration-block-records", type=int, default=0)
    p.add_argument("--sector-runs", action="store_true")
    p.add_argument("--sector-run-model", choices=("independent", "markov"), default="independent")
    p.add_argument("--sampling-manifest", type=Path,
                   help="Preserve original training adjacencies in sector-run-only calibration.")
    p.add_argument("--time-gap-blend", type=float, default=1.,
                   help="Fraction of the fitted arrival gap to apply")
    p.add_argument("--preserve-time-span", action="store_true",
                   help="Scale fitted gaps to the original duration of each generated block")
    p.add_argument("--exclude-idle-gaps-above", type=float, metavar="SECONDS",
                   help="Fit only training arrival gaps at or below this duration")
    methods = p.add_mutually_exclusive_group()
    methods.add_argument("--joint-address-size", action="store_true")
    methods.add_argument("--address-given-size", action="store_true")
    methods.add_argument("--phase-idle-seconds", type=float)
    methods.add_argument("--volume-mix", action="store_true",
                         help="Calibrate volume, operation, address and size while preserving timestamps")
    methods.add_argument("--volume-only", action="store_true",
                         help="Match training volume proportions without changing other request fields")
    methods.add_argument("--time-gaps-only", action="store_true",
                         help="Calibrate arrival gaps while preserving request fields and within-block order")
    methods.add_argument("--size-only", action="store_true",
                         help="Remap only request sizes conditional on volume and opcode")
    methods.add_argument("--sector-runs-only", action="store_true",
                         help="Calibrate only addresses using the fitted sector-run transition rates")
    methods.add_argument("--interpolate-offsets-only", action="store_true",
                         help="Interpolate address quantiles conditional on volume and opcode")
    methods.add_argument("--hot-offsets-only", type=int, metavar="MIN_COUNT",
                         help="Restore repeated training addresses for the same volume, operation and size")
    args = p.parse_args()
    if args.phase_idle_seconds is not None and (not np.isfinite(args.phase_idle_seconds) or args.phase_idle_seconds <= 0):
        p.error("idle gap threshold must be positive and finite")
    if args.calibration_block_records < 0:
        p.error("calibration block size must be nonnegative")
    if not 0 < args.time_gap_blend <= 1:
        p.error("time gap blend must be in (0, 1]")
    if args.exclude_idle_gaps_above is not None and (
            not np.isfinite(args.exclude_idle_gaps_above) or args.exclude_idle_gaps_above <= 0):
        p.error("idle gap threshold must be positive and finite")
    if (args.time_gap_blend != 1. or args.preserve_time_span or args.exclude_idle_gaps_above is not None
            ) and not args.time_gaps_only:
        p.error("time gap options require --time-gaps-only")
    if args.hot_offsets_only is not None and args.hot_offsets_only < 2:
        p.error("repeated addresses require at least two observations")
    if (args.size_only or args.sector_runs_only or args.interpolate_offsets_only or args.hot_offsets_only
            or args.time_gaps_only or args.volume_only) and args.sector_runs:
        p.error("single-field modes cannot be combined with --sector-runs")
    if args.volume_mix and args.sector_runs:
        p.error("apply --sector-runs-only separately to a volume mix result")
    if args.sampling_manifest and not args.sector_runs_only:
        p.error("--sampling-manifest requires --sector-runs-only")
    calibrate(args)
