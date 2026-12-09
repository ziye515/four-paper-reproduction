"""Extract the first LUN0 CSV member with enough rows from the SYSTOR mirror."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from urllib.request import Request, urlopen

URL = ("https://s3.us-east-1.amazonaws.com/cache-datasets/"
       "cache_dataset_txt/2017_systor/tar/systor-17-01.tar")


def fetch(output, min_rows, max_mib):
    output.parent.mkdir(parents=True, exist_ok=True)
    maximum = max_mib * 2**20
    request = Request(URL, headers={"Range": f"bytes=0-{maximum - 1}"})
    inspected = {}
    with urlopen(request, timeout=30) as resp:
        if resp.status != 206:
            raise ValueError("server did not honor the bounded Range request")
        with tarfile.open(fileobj=resp, mode="r|") as tar:
            for member in tar:
                if not member.name.endswith("-LUN0.csv.gz") or not member.isfile():
                    continue
                if member.offset_data + member.size > maximum:
                    raise ValueError(f"no suitable member in first {max_mib} MiB: {inspected}")
                data = tar.extractfile(member).read()
                rows = len(gzip.decompress(data).splitlines()) - 1
                inspected[member.name] = rows
                if rows >= min_rows:
                    break
            else:
                raise ValueError(f"no suitable member: {inspected}")
    with output.open("xb") as stream:
        stream.write(data)
    provenance = {"url": URL, "archive_member": member.name, "rows": rows,
                  "selection": "first LUN0 member in archive order meeting min_rows",
                  "inspected": inspected,
                  "member_sha256": hashlib.sha256(data).hexdigest()}
    output.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--min-rows", type=int, default=60000)
    parser.add_argument("--max-mib", type=int, default=32)
    args = parser.parse_args()
    fetch(args.output, args.min_rows, args.max_mib)
