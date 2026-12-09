"""Fetch one volume from cacheMon's MSR mirror via ZIP byte ranges."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import time
import zipfile

import requests


URL = "https://s3.amazonaws.com/cache-datasets/cache_dataset_txt/2008_msr/msr.zip"


class RemoteZip(io.RawIOBase):
    def __init__(self, session):
        self.session = session
        self.where = 0
        with session.get(URL, headers={"Range": "bytes=0-0"}, stream=True, timeout=(10, 30)) as response:
            self.size = self.verify(response, 0, 0)

    @staticmethod
    def verify(response, start, end):
        response.raise_for_status()
        header = response.headers.get("Content-Range", "")
        if response.status_code != 206 or not header.startswith(f"bytes {start}-{end}/"):
            raise ValueError(f"expected requested range {start}-{end}, received {header!r}")
        return int(header.split("/")[-1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.where, io.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise OSError("negative ZIP offset")
        self.where = base + offset
        return self.where

    def tell(self):
        return self.where

    def read(self, size=-1):
        start = self.where
        stop = self.size if size < 0 else min(self.size, start + size)
        if stop <= start:
            return b""
        body = bytearray()
        for attempt in range(5):
            position = start + len(body)
            try:
                with self.session.get(URL, headers={"Range": f"bytes={position}-{stop-1}"}, stream=True,
                                      timeout=(10, 30)) as response:
                    self.verify(response, position, stop - 1)
                    for block in response.iter_content(chunk_size=65536):
                        body.extend(block)
                if len(body) == stop - start:
                    break
            except requests.RequestException:
                if len(body) == stop - start:
                    break
                if attempt == 4:
                    raise
            time.sleep(2 ** attempt)
        if len(body) != stop - start:
            raise OSError(f"incomplete ZIP range {start}-{stop-1}")
        self.where = stop
        return bytes(body)


def fetch(volume, output):
    if output.exists() or output.suffix != ".gz":
        raise ValueError("use a new .gz output file")
    pending = output.with_suffix(".gz.pending")
    member = f"msr/{volume}.csv"
    try:
        with requests.Session() as session, zipfile.ZipFile(RemoteZip(session)) as archive:
            entry = archive.getinfo(member)
            # Bound the compressed HTTP reads so the entire member never enters memory.
            with archive.open(entry) as data, pending.open("xb") as stream:
                with gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as gz:
                    shutil.copyfileobj(data, gz, length=1024**2)
        sha = hashlib.sha256()
        with pending.open("rb") as stream:
            for block in iter(lambda: stream.read(1024**2), b""):
                sha.update(block)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    info = {"mirror": URL, "archive_member": member, "zip_crc32_verified": f"{entry.CRC:08x}",
            "member_size_bytes": entry.file_size, "gzip_sha256": sha.hexdigest()}
    output.with_suffix(".provenance.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("volume")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    fetch(args.volume, args.output)
