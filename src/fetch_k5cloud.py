"""Resume the official SNIA archive using a locally supplied license script."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time

import requests


ARCHIVE_BYTES = 821_402_876
ARCHIVE = "k5cloud-001.tbz2"
OFFICIAL_SHA1 = "3032cef2ff487f20d640e9b138d2789cb2a29a23"
MIRROR_ARCHIVE = "k5cloud-001-mirror.tbz2"
MIRROR_SHA256 = "edbf132064ea41fea915f97db3bba07060c4e2b46cb9113a16259ccaad2ff1b8"
DOWNLOAD = "https://server2.iotta.snia.org/traces/parallel/26669/download?type=file&mirror_chosen=true&sType=curl"


def retrieve(cookies, path, start, end):
    for attempt in range(15):
        count = path.stat().st_size if path.exists() else 0
        point = start + count
        if point == end + 1:
            return
        if point > end:
            raise ValueError("saved range extends past its expected end")
        try:
            with requests.Session() as session:
                session.cookies.update(cookies)
                with session.get(DOWNLOAD, headers={"Range": f"bytes={point}-{end}"},
                                 stream=True, timeout=(20, 45)) as response:
                    if response.status_code in (408, 429, 500, 502, 503, 504):
                        delay = response.headers.get("Retry-After", "")
                        pause = min(300, max(3 * (attempt + 1), int(delay))) if delay.isdecimal() else 3 * (attempt + 1)
                        print(f"Retrying range {start}-{end}, HTTP {response.status_code}", flush=True)
                        response.close()
                        time.sleep(pause)
                        continue
                    expect = f"bytes {point}-{end}/{ARCHIVE_BYTES}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expect:
                        raise ValueError(f"SNIA returned HTTP {response.status_code} for an authorized range")
                    with path.open("ab") as target:
                        remaining = end - point + 1
                        for block in response.iter_content(64 * 1024):
                            if len(block) > remaining:
                                raise ValueError("SNIA sent more bytes than the requested range")
                            target.write(block)
                            remaining -= len(block)
                        if remaining == 0:
                            return
        except requests.RequestException as error:
            print(f"Retrying range {start}-{end}, {type(error).__name__}", flush=True)
        time.sleep(min(30, 3 * (attempt + 1)))
    raise OSError(f"SNIA range {start}-{end} exceeded the retry limit")


def load_cookies(license_script):
    allowed = {"id", "infodigest", "legal", "user_ip"}
    cookies = requests.cookies.RequestsCookieJar()
    for line in license_script.read_text().splitlines():
        if line.startswith(".iotta.snia.org\t"):
            domain, _, path, _, _, name, value = line.split("\t", 6)
            if name in allowed:
                cookies.set(name, value, domain=domain, path=path, secure=True)
    if set(cookies.keys()) != allowed:
        raise ValueError("the supplied file lacks the official SNIA license cookies")
    return cookies


def download(args):
    args.output.mkdir(parents=True, exist_ok=True)
    final = args.output / ARCHIVE
    mirror = args.output / MIRROR_ARCHIVE
    for existing in (final, mirror):
        if existing.exists():
            raise FileExistsError(existing)
    parts = args.output / "ranges"
    parts.mkdir(exist_ok=True)
    prefix = args.prefix.stat().st_size if args.prefix else 0
    if not 0 <= prefix <= ARCHIVE_BYTES:
        raise ValueError("invalid SNIA archive prefix length")
    plan_file = parts / "plan.json"
    chunk = args.chunk_mib * 2**20
    plan = dict(prefix_bytes=prefix, chunk_bytes=chunk, expected_bytes=ARCHIVE_BYTES)
    if plan_file.exists():
        if json.loads(plan_file.read_text()) != plan:
            raise ValueError("range plan changed since the prior attempt")
    else:
        plan_file.write_text(json.dumps(plan) + "\n")
    ranges = [(start, min(start + chunk, ARCHIVE_BYTES) - 1) for start in range(prefix, ARCHIVE_BYTES, chunk)]
    cookies = load_cookies(args.license_script)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        futures = [workers.submit(retrieve, cookies, parts / f"{start:012d}.part", start, end)
                   for start, end in ranges]
        for (start, end), future in zip(ranges, futures):
            future.result()
            print(f"Downloaded through byte {end} of {ARCHIVE_BYTES}", flush=True)
    pending = args.output / f"{ARCHIVE}.pending"
    sha1, sha256 = hashlib.sha1(), hashlib.sha256()
    with pending.open("wb") as out:
        sources = ([args.prefix] if args.prefix else []) + [parts / f"{start:012d}.part" for start, _ in ranges]
        for path in sources:
            with path.open("rb") as part:
                for block in iter(lambda: part.read(2**20), b""):
                    out.write(block)
                    sha1.update(block)
                    sha256.update(block)
    if pending.stat().st_size != ARCHIVE_BYTES:
        raise OSError("assembled archive size does not match SNIA")
    sha1_value, sha256_value = sha1.hexdigest(), sha256.hexdigest()
    published_match = sha1_value == OFFICIAL_SHA1
    if not (published_match or sha256_value == MIRROR_SHA256):
        raise OSError(f"unrecognized archive digest: SHA-1 {sha1_value}, SHA-256 {sha256_value}")
    if not published_match:
        final = mirror
    subprocess.run(["bzip2", "-t", str(pending)], check=True)
    subprocess.run(["tar", "-tjf", str(pending)], stdout=subprocess.DEVNULL, check=True)
    pending.replace(final)
    print(json.dumps({"archive": final.name, "bytes": ARCHIVE_BYTES, "sha1": sha1_value,
                      "sha256": sha256_value, "matches_published_sha1": published_match}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("license_script", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--prefix", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--chunk-mib", type=int, default=12)
    a = p.parse_args()
    if not (1 <= a.workers <= 12 and 1 <= a.chunk_mib <= 64):
        p.error("expected 1–12 workers and 1–64 MiB ranges")
    download(a)
