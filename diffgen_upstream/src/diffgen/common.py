import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ['Timestamp', 'ID', 'Size']


def config(path=None):
    return json.loads(Path(path or ROOT / 'configs/paper.json').read_text())


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def current_field_result(record):
    """Exclude incomplete runs and the obsolete TraceRAR copied-prefix output."""
    if not record.get('completed'):
        return False
    return (record.get('method') != 'TraceRAR' or
            record.get('route', {}).get('evaluation_mode') == 'fresh_suffix_v1')
