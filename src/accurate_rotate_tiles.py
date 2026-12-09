"""Test a train-fitted address rotation for the long LLGAN cache footprint."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from accurate import read_trace, split_trace


def fit_retention(addresses, period_records, tile_bytes):
    retained = observed = 0
    previous = None
    for start in range(0, len(addresses) - period_records + 1, period_records):
        current = np.unique(addresses[start:start + period_records] // tile_bytes)
        if previous is not None:
            retained += len(np.intersect1d(previous, current, assume_unique=True))
            observed += len(current)
        previous = current
    if not observed:
        raise ValueError("need two complete training periods")
    return retained / observed


def rotate(addresses, sizes, period_records, tile_bytes, tiles_per_region, bounds, retention, rng):
    output = addresses.copy()
    lower, upper = bounds
    lower_tile = (lower + tile_bytes - 1) // tile_bytes
    upper_tile = (upper + 1) // tile_bytes - 1
    tiles = addresses // tile_bytes
    regions = tiles // tiles_per_region
    rotations = {}
    for period, start in enumerate(range(0, len(tiles), period_records)):
        stop = min(start + period_records, len(tiles))
        block_regions = regions[start:stop]
        for region in np.unique(block_regions):
            indices = start + np.flatnonzero(block_regions == region)
            first = max(lower_tile, int(region) * tiles_per_region)
            last = min(upper_tile, (int(region) + 1) * tiles_per_region - 1)
            count = last - first + 1
            if count <= 1:
                continue
            rotation, seen = rotations.get(region, (0, -1))
            if seen < 0 or rng.random() >= retention ** (period - seen):
                rotation = int(rng.integers(count))
            rotations[region] = rotation, period
            indices = indices[(first <= tiles[indices]) & (tiles[indices] <= last)]
            new_tiles = (tiles[indices] - first + rotation) % count + first
            candidate = addresses[indices] + (new_tiles - tiles[indices]) * tile_bytes
            fits = candidate + sizes[indices] - 1 <= upper
            output[indices[fits]] = candidate[fits]
    return output


def run(args):
    metadata = json.loads((args.run / "result.json").read_text())
    config = SimpleNamespace(**metadata["config"])
    unit_field = {"systor": "lun", "spc": "unit", "k5": "volume"}[config.schema]
    address_unit = 512 if config.schema == "spc" else 1
    real, fields, ids = read_trace(args.input, config.schema, config.records)
    prefix_hash = hashlib.sha256(real.astype("<f8", copy=False).tobytes()).hexdigest()
    if prefix_hash != metadata["input_prefix_f64le_sha256"]:
        raise ValueError("input differs from the generator's fitted source")
    time, offset, size, unit = (fields.index(field) for field in ("timestamp", "offset", "size", unit_field))
    training, _ = split_trace(real, config)
    training = training[np.argsort(training[:, time], kind="stable")]
    tile_bytes = args.tile_kib * 1024
    region_bytes = args.region_mib * 1024**2

    with np.load(args.run / "trace.npz", allow_pickle=False) as source:
        bundle = {name: source[name] for name in source.files}
    generated = bundle["generated"]
    if tuple(bundle["fields"]) != fields or bundle["id_values"].tolist() != ids:
        raise ValueError("generated and training volume codes or schemas differ")
    order = np.argsort(generated[:, time], kind="stable")
    addresses = np.rint(generated[order, offset]).astype(np.int64) * address_unit
    sizes = np.rint(generated[order, size]).astype(np.int64)
    units = generated[order, unit]
    new_addresses = addresses.copy()
    rng = np.random.default_rng(args.seed)
    profiles = {}
    for code, identity in enumerate(ids):
        observed = training[training[:, unit] == code]
        selected = np.flatnonzero(units == code)
        if len(observed) < 2 * args.period_records or not len(selected):
            continue
        train_address = np.rint(observed[:, offset]).astype(np.int64) * address_unit
        upper = int(np.max(train_address + np.rint(observed[:, size]).astype(np.int64) - 1))
        bounds = int(train_address.min()), upper
        fitted = fit_retention(train_address, args.period_records, tile_bytes)
        retention = fitted if args.retention is None else args.retention
        new_addresses[selected] = rotate(
            addresses[selected], sizes[selected], args.period_records, tile_bytes, region_bytes // tile_bytes,
            bounds, retention, rng)
        profiles[identity] = (fitted, retention, bounds)
    if not profiles:
        raise ValueError("no volume has two complete training periods and generated requests")
    generated[order, offset] += (new_addresses - addresses) // address_unit
    same_unit = units[1:] == units[:-1]
    contiguous = same_unit & (addresses[1:] == addresses[:-1] + sizes[:-1])
    new_contiguous = same_unit & (new_addresses[1:] == new_addresses[:-1] + sizes[:-1])
    audit = {
        "source": str(args.run), "training_source": str(args.input), "seed": args.seed,
        "period_records": args.period_records, "tile_bytes": tile_bytes, "region_bytes": region_bytes,
        "address_unit_bytes": address_unit,
        "volume_profiles": {identity: {"training_tile_retention": fitted, "rotation_retention": retention,
                                       "training_address_bounds_inclusive": bounds}
                            for identity, (fitted, retention, bounds) in profiles.items()},
        "shifted_requests": int(np.count_nonzero(new_addresses != addresses)),
        "adjacent_contiguous_pairs": {"original": int(contiguous.sum()), "rotated": int(new_contiguous.sum()),
                                      "preserved": int(np.count_nonzero(contiguous & new_contiguous))},
    }
    if len(ids) == 1:
        audit.update(audit["volume_profiles"][ids[0]])
    metadata["address_rotation"] = audit
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "trace.npz", **bundle)
    (args.output / "result.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--period-records", type=int, required=True)
    parser.add_argument("--tile-kib", type=int, default=1024)
    parser.add_argument("--region-mib", type=int, default=256)
    parser.add_argument("--retention", type=float, choices=(0.0, 1.0),
                        help="Use always-redraw or static controls instead of training-fitted tile retention")
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    if (min(args.period_records, args.tile_kib, args.region_mib) < 1
            or args.region_mib * 1024 % args.tile_kib
            or args.region_mib * 1024 <= args.tile_kib):
        parser.error("positive periods are required, and regions must contain at least two whole tiles")
    run(args)

