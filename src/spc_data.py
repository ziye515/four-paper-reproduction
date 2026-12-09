"""Save the first 60k original SPC records with deterministic compression."""
import argparse
import bz2
import gzip
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def main(ds, out):
    url = f"https://skulddata.cs.umass.edu/traces/storage/{ds}.spc.bz2"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{ds}-first60000.csv.gz"
    if target.exists():
        raise FileExistsError(target)
    tmp = target.with_suffix(".part")
    sha = hashlib.sha256()
    try:
        with urlopen(url, timeout=12) as response, bz2.BZ2File(response) as stream, tmp.open("xb") as t:
            with gzip.GzipFile(filename="", fileobj=t, mode="wb", mtime=0) as sink:
                for index in range(60_000):
                    line = stream.readline(2048)
                    cols = line.rstrip().split(b",")
                    if len(cols) != 5 or cols[3].lower() not in (b"r", b"w"):
                        raise ValueError(f"unexpected SPC layout at line {index+1}")
                    sha.update(line)
                    sink.write(line)
        tmp.rename(target)
    finally:
        tmp.unlink(missing_ok=True)
    provenance = dict(url=url, prefix_rows=60000, uncompressed_prefix_sha256=sha.hexdigest(),
                      whole_file_verified=False)
    (out/f"{ds}.provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    print(json.dumps(provenance))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("Financial1", "WebSearch1"))
    p.add_argument("output", type=Path)
    a = p.parse_args()
    main(a.dataset, a.output)
