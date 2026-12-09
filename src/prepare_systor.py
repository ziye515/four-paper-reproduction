"""Extract valid six-field Systor records from the locally cached zstd prefix."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

import zstandard


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(source, output):
    header = b"Timestamp,Response,IOType,LUN,Offset,Size"
    count, skipped = 0, 0
    pending = output.with_suffix(".pending")
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as compressed, pending.open("xb") as target:
        reader = zstandard.ZstdDecompressor().stream_reader(compressed)
        with io.BufferedReader(reader) as lines, gzip.GzipFile(filename="", mode="wb",
                                                              fileobj=target, mtime=0) as result:
            result.write(header + b"\n")
            for line in lines:
                row = line.strip().split(b",")
                if len(row) != 6 or row[2] not in (b"R", b"W") or not all(x.isdigit() for x in row[3:]):
                    skipped += 1
                    continue
                float(row[0])
                float(row[1])
                result.write(b",".join(row) + b"\n")
                count += 1
    if count < 60_000:
        raise ValueError(f"Only {count} six-field records in {source}")
    pending.replace(output)
    provenance = {"source": str(source), "source_sha256": sha256(source),
                  "output_sha256": sha256(output), "records": count,
                  "skipped_headers_or_incomplete_lines": skipped, "fields": header.decode()}
    output.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    prepare(args.source, args.output)
