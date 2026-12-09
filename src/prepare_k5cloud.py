"""Read a named K5Cloud volume directly from the official SNIA tar.bz2."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import tarfile


PART_001_VOLUME_0 = "k5cloud/dataset1/20171003/0"


def prepare(archive_path, member_name, output, limit):
    digest = hashlib.sha256()
    count = write_count = 0
    volume = None
    with tarfile.open(archive_path, "r|bz2") as archive:
        for member in archive:
            if member.name == member_name and member.isfile():
                break
        else:
            raise ValueError(f"archive does not contain {member_name}")
        with archive.extractfile(member) as raw, output.open("xb") as compressed:
            with gzip.GzipFile(filename="", fileobj=compressed, mode="wb", mtime=0) as target:
                for line in raw:
                    count += 1
                    fields = next(csv.reader([line.decode("ascii").strip()]))
                    if len(fields) != 5:
                        raise ValueError(f"expected five fields in record {count}")
                    ident, timestamp, op, offset, size = fields
                    if count == 1:
                        volume = ident
                    if (ident != volume or op not in {"R", "W"} or not math.isfinite(float(timestamp))
                            or float(timestamp) < 0 or int(offset) < 0 or int(size) <= 0):
                        raise ValueError(f"invalid record {count} in {member_name}")
                    write_count += op == "W"
                    digest.update(line)
                    target.write(line)
                    if limit and count == limit:
                        break
    if (limit and count != limit) or not count:
        raise ValueError(f"only {count} records in {member_name}")
    return dict(dataset="SNIA K5Cloud Dataset 1, Part 001", source_trace_id=26669,
                archive_filename=archive_path.name, member=member_name, member_bytes=member.size,
                volume=volume, records=count, write_fraction=write_count / count,
                uncompressed_sha256=digest.hexdigest(), selection="file prefix" if limit else "whole member",
                fields=["volume", "timestamp_seconds", "opcode", "offset_bytes", "size_bytes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--member", default=PART_001_VOLUME_0)
    parser.add_argument("--records", type=int, default=60_000, help="0 reads the full tar member")
    args = parser.parse_args()
    pending = args.output.with_suffix(".gz.pending")
    if args.output.suffix != ".gz" or args.records < 0 or args.output.exists() or pending.exists():
        parser.error("use a new .gz output path and a nonnegative record count")
    try:
        result = prepare(args.archive, args.member, pending, args.records)
        pending.replace(args.output)
    finally:
        pending.unlink(missing_ok=True)
    args.output.with_suffix(".provenance.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
