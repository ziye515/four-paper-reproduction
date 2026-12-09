"""Extract a real, timestamp-sorted prefix from a public Systor LUN mirror."""
import argparse
from contextlib import closing
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import time

import requests
import zstandard


MIRROR = "https://s3.us-east-1.amazonaws.com/cache-datasets/cache_dataset_txt/2017_systor"
HEADER = b"Timestamp,Response,IOType,LUN,Offset,Size"


def range_blocks(url, limit, metadata):
    received = 0
    failures = 0
    with requests.Session() as session:
        while received < limit:
            stop = min(received + 2 * 2**20, limit) - 1
            try:
                headers = {"Range": f"bytes={received}-{stop}"}
                if metadata.get("etag"):
                    headers["If-Match"] = metadata["etag"]
                with session.get(url, headers=headers, stream=True, timeout=(12, 25)) as response:
                    response.raise_for_status()
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status_code != 206 or not match or tuple(map(int, match.groups()[:2])) != (received, stop):
                        raise ValueError("Systor mirror did not return the requested byte range")
                    observed = dict(etag=response.headers.get("ETag"), size=int(match[3]))
                    if metadata and metadata != observed:
                        raise ValueError("Systor object changed during extraction")
                    metadata.update(observed)
                    for block in response.iter_content(65536):
                        if received + len(block) > stop + 1:
                            raise ValueError("Systor mirror returned excess bytes")
                        received += len(block)
                        yield block
                    if received != stop + 1:
                        raise requests.ConnectionError("incomplete Systor range")
                failures = 0
            except requests.RequestException:
                failures += 1
                if failures > 4:
                    raise
                print(f"Retrying Systor range at byte {received}", flush=True)
                time.sleep(2 * failures)


def extract(lun, records, output, range_mib=8):
    url = f"{MIRROR}/2016_LUN{lun}.csv.sort.zst"
    request_bytes = range_mib * 2**20
    digest = hashlib.sha256()
    parsed_digest = hashlib.sha256()
    decoder = zstandard.ZstdDecompressor().decompressobj()
    received = count = writes = headers_seen = missing_response = 0
    partial = b""
    first_timestamp = None
    last_timestamp = -1.0
    pending = output.with_suffix(".gz.pending")
    metadata = {}
    with closing(range_blocks(url, request_bytes, metadata)) as blocks:
        try:
            with pending.open("xb") as file, gzip.GzipFile(fileobj=file, mode="wb", mtime=0, filename="") as trace:
                trace.write(HEADER + b"\n")
                for block in blocks:
                    digest.update(block)
                    received += len(block)
                    lines = (partial + decoder.decompress(block)).split(b"\n")
                    partial = lines.pop()
                    for line in lines:
                        line = line.rstrip(b"\r")
                        if line == HEADER:
                            headers_seen += 1
                            continue
                        clock, duration, operation, identifier, offset, size = line.split(b",")
                        if not duration:
                            missing_response += 1
                            continue
                        clock, duration = float(clock), float(duration)
                        if (not math.isfinite(clock) or not math.isfinite(duration) or clock < last_timestamp
                                or operation not in (b"R", b"W") or int(identifier) != lun
                                or int(offset) < 0 or int(size) <= 0):
                            raise ValueError(f"invalid source line in LUN {lun} at record {count + 1}")
                        if first_timestamp is None:
                            first_timestamp = clock
                        last_timestamp = clock
                        count += 1
                        writes += operation == b"W"
                        line += b"\n"
                        trace.write(line)
                        parsed_digest.update(line)
                        if count == records:
                            break
                    if count == records:
                        break
            if count != records:
                raise ValueError(f"only {count} validated rows inside the bounded range")
            pending.replace(output)
        finally:
            pending.unlink(missing_ok=True)
        return {"url": url, "lun": lun, "records": records, "writes": writes, "write_fraction": writes / records,
                "first_timestamp": first_timestamp, "last_timestamp": last_timestamp, "skipped_headers": headers_seen,
                "skipped_missing_response": missing_response,
                "requested_range_bytes": request_bytes, "received_prefix_bytes": received,
                "received_prefix_sha256": digest.hexdigest(),
                "records_sha256": parsed_digest.hexdigest(), "object_etag": metadata["etag"],
                "object_bytes": metadata["size"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lun", type=int, choices=(0, 1, 2, 3, 4, 6))
    parser.add_argument("output", type=Path)
    parser.add_argument("--records", type=int, default=60_000)
    parser.add_argument("--range-mib", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".gz" or min(args.records, args.range_mib) < 1:
        parser.error("expected a new gzip output path and a positive record count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    provenance = extract(args.lun, args.records, args.output, args.range_mib)
    args.output.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance), flush=True)
