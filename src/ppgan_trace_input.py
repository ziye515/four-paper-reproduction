"""Load the block trace consumed by PPGAN training and replay."""

import gzip

import numpy as np


def msr(path):
    """Preserve FILETIME precision until the trace origin has been subtracted."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return tuple(archive[key] for key in ("t", "op", "lba", "size"))

    import pandas as pd

    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(path, "rt") as source:
        frame = pd.read_csv(source, header=None, usecols=[0, 3, 4, 5],
                            dtype={0: "int64", 3: "category", 4: "int64", 5: "int64"})
    ticks = frame[0].to_numpy()
    op = frame[3].map({"Read": 0, "Write": 1}).to_numpy()
    if np.isnan(op.astype(float)).any():
        raise ValueError("unrecognized MSR operation")
    return (ticks - ticks.min()) / 1e7, op.astype(np.int8), frame[4].to_numpy(), frame[5].to_numpy()
