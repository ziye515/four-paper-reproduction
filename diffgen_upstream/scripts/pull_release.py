#!/usr/bin/env python3
"""Resume transfer of the immutable VM release, then verify every archive entry."""
import datetime
import hashlib
import json
from pathlib import Path
import sys

from package_reproduction import CAP, verify
from pull_snapshot import download_chunk, remote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import save_json

REMOTE_PATH = '/home/ziye/diffgen-reproduction/results/release/DiffGen-source-results.zip'
CHUNK = 65536


def main():
    out = ROOT / 'results/release'
    out.mkdir(parents=True, exist_ok=True)
    state = ROOT / 'build/release-transfer.json'
    state.parent.mkdir(exist_ok=True)
    partial = out / 'DiffGen-source-results.zip.part'
    target = out / 'DiffGen-source-results.zip'
    if state.exists():
        info = json.loads(state.read_text())
    else:
        code = (
            'import hashlib,json; from pathlib import Path; '
            f'p=Path({REMOTE_PATH!r}); '
            f'assert p.is_file() and p.stat().st_size<={CAP}; '
            'digest=hashlib.sha256(p.read_bytes()).hexdigest(); '
            'snapshot=p.with_name("DiffGen-source-results-"+digest+".zip"); '
            'snapshot.exists() or snapshot.hardlink_to(p); '
            'print(json.dumps({"path":str(snapshot),"size":snapshot.stat().st_size,'
            '"sha256":digest}))'
        )
        info = json.loads(remote(code))
        save_json(state, info)
    snapshot_path = str(Path(REMOTE_PATH).with_name('DiffGen-source-results-' + info['sha256'] + '.zip'))
    if info['path'] != snapshot_path or not 0 < info['size'] <= CAP:
        raise ValueError('Release transfer state exceeds the fixed source/size budget.')
    if partial.exists() and partial.stat().st_size > info['size']:
        raise ValueError('Partial release exceeds the immutable archive size.')
    offset = partial.stat().st_size if partial.exists() else 0
    chunks = (info['size'] + CHUNK - 1) // CHUNK
    print(f'Release budget: <= {chunks} chunks, {info["size"]} bytes; resuming at {offset}.', flush=True)
    while offset < info['size']:
        download_chunk(info, partial, offset, min(CHUNK, info['size'] - offset))
        offset = partial.stat().st_size
        print(f'Pulled release {offset}/{info["size"]}', flush=True)
    if hashlib.sha256(partial.read_bytes()).hexdigest() != info['sha256']:
        raise ValueError('Release archive SHA-256 mismatch; no files were extracted.')
    verify(partial)
    partial.replace(target)
    save_json(out / 'verification.json', {
        'verified_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'archive': target.name, 'bytes': info['size'], 'sha256': info['sha256'],
        'all_entry_hashes_verified': True, 'target_complete': False,
    })
    state.unlink()
    print(f'Verified local release: {target}; SHA256={info["sha256"]}', flush=True)


if __name__ == '__main__':
    main()
