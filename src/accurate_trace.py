"""Read source traces for LLGAN training and replay."""
import bz2
import csv
import gzip

import numpy as np


SCHEMA = {
    "systor": ("timestamp", "response", "opcode", "lun", "offset", "size"),
    "spc": ("unit", "offset", "size", "opcode", "timestamp"),
    "k5": ("volume", "timestamp", "opcode", "offset", "size"),
}


def read_trace(path, schema, limit, *, omit_response=False):
    fields = SCHEMA[schema]
    op_index = fields.index("opcode")
    id_field = {"systor": "lun", "spc": "unit", "k5": "volume"}[schema]
    id_index = fields.index(id_field)
    selected = [i for i, name in enumerate(fields) if not (omit_response and name == "response")]
    ids = {}
    rows = np.empty((limit, len(selected)), dtype=np.float64)
    records = 0
    opener = {".gz": gzip.open, ".bz2": bz2.open}.get(path.suffix, open)
    with opener(path, "rt", newline="") as stream:
        for i, row in enumerate(csv.reader(stream)):
            if not row:
                continue
            if len(row) != len(fields):
                raise ValueError(f"{path}:{i+1}: expected {len(fields)} fields")
            op = row[op_index].strip().lower()
            if i == 0 and op in ("iotype", "opcode", "op", "operation", "rw", "io_type"):
                continue
            if op not in ("r", "w", "read", "write"):
                raise ValueError(f"{path}:{i+1}: unexpected opcode {op}")
            raw_id = row[id_index].strip()
            row[id_index] = ids.setdefault(raw_id, len(ids))
            row[op_index] = float(op in ("w", "write"))
            row = [float(row[j]) for j in selected]
            if not np.isfinite(row).all():
                raise ValueError(f"{path}:{i+1}: non-finite values")
            rows[records] = row
            records += 1
            if records == limit:
                break
    if records != limit:
        raise ValueError(f"{path}: need {limit:,} data records; got {records:,}")
    return rows, tuple(fields[j] for j in selected), list(ids)
