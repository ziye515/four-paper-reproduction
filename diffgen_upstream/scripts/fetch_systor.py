#!/usr/bin/env python3
"""Stream only the first real CSV prefix from an authorized SNIA download.

The official script contains IP-bound cookies and must stay in a private path,
outside versioned artifacts. It is read, never executed, and no cookie is logged.
HTTPS certificate verification is required. No full multi-GB archive is saved.
"""
import argparse
import gzip
import hashlib
import http.cookiejar
import io
from pathlib import Path
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import save_json, sha256


class BudgetReader(io.RawIOBase):
    def __init__(self, source, limit=64*1024*1024):
        self.source, self.limit, self.total = source, limit, 0
        self.start = time.monotonic()

    def readable(self):
        return True

    def read(self, n=-1):
        if time.monotonic()-self.start > 110:
            raise TimeoutError('SYSTOR download exceeded 110 seconds')
        if n < 0:
            n = self.limit-self.total
        if self.total + n > self.limit:
            raise ValueError('SYSTOR prefix download exceeded 64 MiB resource cap')
        data = self.source.read(n)
        self.total += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--download-script', required=True, type=Path)
    a = p.parse_args()
    text = a.download_script.read_text()
    cookie_text = re.search(r"cat >> \$cookies << 'EOF'\n(.*?)\nEOF", text, re.S)[1]
    host = re.search(r'url="http://([^/]+)/traces/', text)[1]
    # Use the official script's host and cookies; do not forge IPs or digests.
    jar = http.cookiejar.CookieJar()
    for line in cookie_text.splitlines():
        if not line or line.startswith('#'):
            continue
        domain, domain_flag, path, secure, expires, name, value = line.split('\t')
        jar.set_cookie(http.cookiejar.Cookie(0,name,value,None,False,domain,True,domain.startswith('.'),path,True,
                                             secure=='TRUE',None,True,None,None,{},False))
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    url = f'https://{host}/traces/block-io/4967/download?type=file&mirror_chosen=true&sType=curl'
    req = urllib.request.Request(url, headers={'Range':'bytes=0-67108863'})
    raw_path = ROOT / 'data/raw/systor-first10000.csv'
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with opener.open(req, timeout=25) as response:
        budget = BudgetReader(response)
        stream = io.BufferedReader(budget)
        prefix = stream.peek(512)
        if prefix.lstrip().startswith((b'<', b'internal iotta error')):
            # Return only an error sentence, never response cookies or tokens.
            error = stream.read(4096).decode(errors='replace')
            current_ip = re.search(r'Your current IP address is[^<\n]*', error)
            raise RuntimeError('SNIA did not return a trace archive. ' + (current_ip[0] if current_ip else 'Check official script IP and mirror availability.'))
        with tarfile.open(fileobj=stream, mode='r|*') as archive:
            for member in archive:
                if not member.isfile():
                    continue
                name = member.name.lower()
                if name.endswith(('.csv','.csv.gz')):
                    data = archive.extractfile(member)
                    if name.endswith('.gz'):
                        data = gzip.GzipFile(fileobj=data)
                    with raw_path.with_suffix('.download').open('wb') as out:
                        header = data.readline()
                        out.write(header)
                        for i in range(10000):
                            line = data.readline()
                            if not line:
                                raise ValueError(f'first SYSTOR CSV ended at {i} data rows')
                            out.write(line)
                    raw_path.with_suffix('.download').replace(raw_path)
                    meta = {'source_url':url, 'archive_member':member.name,
                            'downloaded_bytes':budget.total, 'records':10000,
                            'raw_prefix_sha256':sha256(raw_path),
                            'header':header.decode().strip(),
                            'integrity_note':'streamed prefix; entire archive checksum not verified',
                            'license':'SNIA license accepted by user on 2026-10-29; retain notice in evidence/systor-license.txt'}
                    save_json(ROOT / 'evidence/systor-download.json', meta)
                    print(meta)
                    return
    raise ValueError('no CSV member in first 64MiB of SYSTOR archive')


if __name__ == '__main__':
    main()
