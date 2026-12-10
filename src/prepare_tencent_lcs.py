"""Download a public Tencent LCS v2 volume and decode the first seven days."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import struct
import time

import numpy as np
import requests
import zstandard


BUCKET = "https://s3.amazonaws.com/cache-datasets/cache_dataset_lcs/tencentBlock"
MAGIC = 0x123456789ABCDEF0
HEADER_BYTES = 8192
OBJECT_ID_STRIDE = 100 * 2**28
FORMAT = np.dtype([("timestamp", "<u4"), ("object_id", "<u8"), ("size", "<u4"),
                   ("operation_and_volume", "<u4"), ("next_access", "<i8")])


def fetch_range(url, etag, size, part, first, end):
    for attempt in range(6):
        position = first + (part.stat().st_size if part.is_file() else 0)
        if position == end:
            return
        if position > end:
            raise ValueError(f"range data exceed its declared size: {part}")
        headers = {"Range": f"bytes={position}-{end - 1}", "If-Match": etag}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(12, 45)) as response:
                response.raise_for_status()
                if (response.status_code != 206
                        or response.headers.get("Content-Range") != f"bytes {position}-{end - 1}/{size}"
                        or response.headers.get("ETag") != etag):
                    raise ValueError(f"invalid source range starting at {position}")
                with part.open("ab") as output:
                    for block in response.iter_content(65536):
                        position += len(block)
                        if position > end:
                            raise ValueError(f"source range extends past byte {end}")
                        output.write(block)
                if position == end:
                    return
        except requests.RequestException as error:
            print(f"Retrying source range {first}-{end - 1}, {type(error).__name__}", flush=True)
        time.sleep(2 * (attempt + 1))
    raise OSError(f"source range {first}-{end - 1} exhausted retries")


def download(meta, output, workers):
    url = f"{BUCKET}/{meta['volume']}.lcs.zst"
    size, etag = meta["compressed_bytes"], meta["source_etag"]
    if output.is_file():
        if output.stat().st_size != size:
            raise ValueError("Existing source has a different size")
        return url
    directory = output.with_suffix(".ranges")
    directory.mkdir(parents=True, exist_ok=True)
    ranges = [(start, min(start + 2**20, size)) for start in range(0, size, 2**20)]
    parts = [directory / f"{start:010d}.part" for start, _ in ranges]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(fetch_range, url, etag, size, part, start, end)
                 for part, (start, end) in zip(parts, ranges)]
        for task in tasks:
            task.result()
    pending = output.with_suffix(".pending")
    with pending.open("wb") as stream:
        for part in parts:
            with part.open("rb") as block:
                shutil.copyfileobj(block, stream)
    if pending.stat().st_size != size:
        raise ValueError("assembled source file length differs from the mirror")
    pending.replace(output)
    return url


def decode(source, output, volume, expected, days):
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        first = stream.read(32768)
        digest.update(first)
        if hashlib.sha256(first).hexdigest() != expected["prefix_sha256"]:
            raise ValueError("source prefix does not match the verified Tencent probe")
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
        stream.seek(0)
        with zstandard.ZstdDecompressor().stream_reader(stream) as reader:
            payload = reader.read()
    source_sha256 = digest.hexdigest()
    if expected.get("source_sha256", source_sha256) != source_sha256:
        raise ValueError("source SHA-256 differs from the archived volume")
    head = struct.unpack_from("<9Q", payload)
    magic, version, _, count, _, total_bytes, _, start, end = head
    if (magic != MAGIC or version != 2 or count != expected["rows"]
            or start != expected["start"] or end != expected["end"] or total_bytes != count * 4096
            or len(payload) != HEADER_BYTES + count * FORMAT.itemsize):
        raise ValueError("Tencent LCS v2 header or record count mismatch")
    raw = np.frombuffer(payload, dtype=FORMAT, count=count, offset=HEADER_BYTES)
    timestamps = raw["timestamp"].astype(np.int64)
    if timestamps.min() != start or timestamps.max() != end or np.any(np.diff(timestamps) < 0):
        raise ValueError("unexpected Tencent timestamp ordering or extent")
    tags = raw["operation_and_volume"]
    operation = tags & 255
    object_base = volume * OBJECT_ID_STRIDE
    if (np.any(tags >> 8 != volume) or not np.isin(operation, (12, 13)).all()
            or not np.all(raw["size"] == 4096) or np.any(raw["object_id"] < object_base)):
        raise ValueError("unexpected volume, opcode, 4 KiB block size, or object ID")
    keep = timestamps < start + days * 86400
    time = timestamps[keep] - start
    write = (operation[keep] == 13).astype(np.int8)
    offset = ((raw["object_id"][keep] - object_base) * 4096).astype(np.int64)
    size = raw["size"][keep].astype(np.int64)
    pending = output.with_suffix(".npz.pending")
    try:
        with pending.open("wb") as fh:
            np.savez_compressed(fh, t=time.astype(np.float64), op=write, lba=offset, size=size)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    return {"source_sha256": source_sha256, "lcs_record_count": count, "calendar_days": days,
            "first_timestamp_seconds": start, "source_last_timestamp_seconds": end,
            "records_per_day": np.bincount(time // 86400, minlength=days).tolist(),
            "writes_per_day": np.bincount(time[write == 1] // 86400, minlength=days).tolist(),
            "write_fraction": float(write.mean()), "maximum_byte_address": int(offset.max()),
            "operation_encoding": {"12": "read", "13": "write"},
            "address_mapping": "(object_id - volume * 100 * 2**28) * 4096",
            "unit": "4 KiB block accesses derived from original requests"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe", type=Path)
    p.add_argument("volume", type=int)
    p.add_argument("directory", type=Path)
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    expected = next(record for record in json.loads(args.probe.read_text())["volumes"]
                    if record["volume"] == args.volume)
    if not 1 <= args.workers <= 8 or not 1 <= args.days <= 9 or expected["version"] != 2:
        p.error("invalid number of days or workers or unverified source version")
    args.directory.mkdir(parents=True, exist_ok=True)
    source = args.directory / f"{args.volume}.lcs.zst"
    converted = args.directory / f"tencent-{args.volume}.npz"
    if converted.exists():
        p.error("converted output already exists")
    url = download(expected, source, args.workers)
    result = {**expected, **decode(source, converted, args.volume, expected, args.days), "url": url}
    converted.with_suffix(".provenance.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
