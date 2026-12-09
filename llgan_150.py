"""Bounded CPU experiment on the NAS24 paper, existing traces and matched retraining."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from accurate_trace import read_trace
from accurate_cache import cache_hits

CASES = {
    "Financial1": ("spc", "../data/spc/Financial1.spc.bz2", 1000000),
    "K5Cloud-v0": ("k5", "data/k5cloud-part001-volume0-full.csv.gz", 800000),
    "Systor-LUN0": ("systor", "data/systor-official-single-file.csv.gz", 1000000),
    "WebSearch1": ("spc", "../data/spc/WebSearch1.spc.bz2", 1000000),
}
SEEDS = (1729, 2191, 3727)
METHODS = ("LLGAN", "WLLGAN", "LCGAN", "WLCGAN", "OGAN")
PREFIX = 60000


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def partitions():
    blocks = np.arange(PREFIX).reshape(-1, 60)
    order = np.random.default_rng(1204).permutation(len(blocks))
    return (blocks[np.sort(order[:800])].ravel(), blocks[np.sort(order[800:])].ravel())


def profile(rows, fields):
    op = rows[:, fields.index("opcode")].astype(bool)
    size = rows[:, fields.index("size")]
    return dict(records=len(rows), write_pct=100*float(op.mean()), read_GB=float(size[~op].sum()/1e9),
                write_GB=float(size[op].sum()/1e9), total_GB=float(size.sum()/1e9),
                span_s=float(np.ptp(rows[:, fields.index("timestamp")])),
                zero_size=int(np.count_nonzero(size == 0)))


def source_data(name):
    schema, src, count = CASES[name]
    prefix, fields, ids = read_trace(HERE/src, schema, PREFIX)
    long, common, long_ids = read_trace(HERE/src, schema, count, omit_response=True)
    if ids != long_ids[:len(ids)] or not np.array_equal(prefix[:, [fields.index(k) for k in common]], long[:PREFIX]):
        raise ValueError(f"{name}: prefix mismatch")
    return prefix, fields, ids, long, common


class KernelPanel:
    """Fixed reference normalization, real-trained bandwidth and paired evaluation draws."""
    def __init__(self, train, ref, op):
        self.lo = train.min(0)
        hi = train.max(0)
        self.lo[op], hi[op] = 0, 1
        self.span = np.where(hi > self.lo, hi-self.lo, 1)
        rng = np.random.default_rng(1204)
        sample = self.norm(train[rng.choice(len(train), 4096, replace=False)])
        self.sigma2 = max(float(np.median(np.sum((sample[::2]-sample[1::2])**2, axis=1))), 1e-12)
        self.refs = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            i = rng.choice(len(ref), 1024, replace=False)
            a, b = np.split(self.norm(ref[i]), 2)
            self.refs.append((a, self.within(a), self.distance(a, self.within(a), b)))

    def norm(self, x):
        return 2*(x-self.lo)/self.span - 1

    def kernel(self, a, b):
        return np.exp(-cdist(a, b, "sqeuclidean")/(2*self.sigma2))

    def within(self, x):
        return (self.kernel(x, x).sum()-len(x))/(len(x)*(len(x)-1))

    def distance(self, a, aa, b):
        return float(aa+self.within(b)-2*self.kernel(a, b).mean())

    def score(self, rows):
        scores = []
        for seed, (a, aa, _) in zip(SEEDS, self.refs):
            rng = np.random.default_rng(seed + 100)
            b = self.norm(rows[rng.choice(len(rows), len(a), replace=False)])
            scores.append(self.distance(a, aa, b))
        return dict(mmd=float(np.sqrt(np.maximum(scores, 0)).mean()),
                    mmd2_u=scores, sigma2=self.sigma2,
                    real_real_mmd=float(np.sqrt(np.maximum([r[2] for r in self.refs], 0)).mean()))


def load_artifact(path, fields, ids, fingerprint):
    record = json.loads((path/"result.json").read_text(encoding="utf-8"))
    if record["input_prefix_f64le_sha256"] != fingerprint:
        raise ValueError(f"{path}: nonmatching input")
    if record["config"]["split_seed"] != 1204 or record["config"]["split_steps"] != 60:
        raise ValueError(f"{path}: nonmatching held-out windows")
    with np.load(path/"trace.npz", allow_pickle=False) as data:
        if data["id_values"].tolist() != ids or data["fields"].tolist() != list(fields):
            raise ValueError(f"{path}: incompatible volume labels or fields")
        return data["generated"], record


def quantiles(x, empirical):
    """Map ranks (using midranks for ties) to a sorted empirical distribution."""
    values, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    q = (counts.cumsum() - counts/2) / len(x)
    return np.sort(empirical)[np.minimum((q*len(empirical)).astype(int), len(empirical)-1)][inverse]


def decode(raw, train, fields):
    # Local alternative to the paper. All fitted quantities use the 48k train rows.
    out = raw.copy()
    t, op, size, addr = (fields.index(k) for k in ("timestamp", "opcode", "size", "offset"))
    unit = next(fields.index(k) for k in ("volume", "lun", "unit") if k in fields)
    out[:, t] = quantiles(raw[:, t], train[:, t])
    edges = np.unique(np.quantile(train[:, t], [.25,.5,.75]))
    epochs = np.searchsorted(edges, out[:, t])
    rt = np.searchsorted(edges, train[:, t])
    rng = np.random.default_rng(1204)
    for phase in np.unique(epochs):
        at = np.flatnonzero(epochs == phase)
        pool = train[rt == phase]
        if not len(pool):
            pool = train
        # Rank within phase; randomize equal ranks via a fixed tie breaker.
        order = at[np.lexsort((rng.random(len(at)), raw[at, unit]))]
        out[order, unit] = np.sort(pool[:, unit])[np.arange(len(at))*len(pool)//len(at)]
        for volume in np.unique(out[at, unit]):
            group = at[out[at, unit] == volume]
            support = pool[pool[:, unit] == volume]
            op_order = group[np.lexsort((rng.random(len(group)), raw[group, op]))]
            nw = round(len(group)*support[:, op].mean())
            out[group, op] = 0
            if nw:
                out[op_order[-nw:], op] = 1
            for wr in np.unique(out[group, op]):
                ix = group[out[group, op] == wr]
                rows = support[(support[:, op] == wr) & (support[:, size] > 0)]
                if not len(rows):
                    rows = train[(train[:, op] == wr) & (train[:, size] > 0)]
                if not len(rows):
                    raise ValueError("no positive-size training support for operation")
                for col in (size, addr):
                    out[ix, col] = quantiles(raw[ix, col], rows[:, col])
    return out


def audit(a):
    prefix, fields, ids, long, common = source_data(a.case)
    i, v = partitions()
    train = prefix[i]
    fp = hashlib.sha256(prefix.astype("<f8").tobytes()).hexdigest()
    xcols = [fields.index(k) for k in common]
    t = common.index("timestamp")
    prefix_score = KernelPanel(train, prefix[v], fields.index("opcode"))
    # Independent source interval in file order, sorted locally when evaluating cache.
    suffix_score = KernelPanel(train[:, xcols], long[600000:], common.index("opcode"))
    summaries = {k:profile(x, common) for k,x in (("prefix",long[:PREFIX]),("full",long),("suffix",long[600000:]))}
    address_unit = 512 if CASES[a.case][0]=="spc" else 1

    def cache(x):
        x = x[x[:,common.index("size")] > 0]
        return cache_hits(x, common, 1024*256, 4096, address_unit, False)["request_hit_rate"]

    summaries["full"]["cache_request_hit_1GiB"] = cache(long)
    result = dict(dataset=a.case, prefix_sha256=fp, source=summaries, existing_models={}, comparisons={})
    result["prefix_blocks_vs_suffix"] = suffix_score.score(train[:,xcols])
    for name in METHODS:
        path = a.runs/"training"/f"{a.case}-{name}"
        x, _ = load_artifact(path,fields,ids,fp)
        result["existing_models"][name] = prefix_score.score(x)
    for seed in SEEDS:
        path = a.runs/"training"/f"{a.case}-paper-confirm-s{seed}"
        raw, record = load_artifact(path,fields,ids,fp)
        if len(raw) != len(long):
            raise ValueError(f"unequal generated length {path}")
        pair = {}
        for name,out in (("original",raw),("conditional",decode(raw,train,fields))):
            source = out[:,xcols]
            chronological = np.argsort(source[:,t],kind="stable")
            pair[name] = dict(prefix=prefix_score.score(out), full=profile(source,common),
                              suffix=suffix_score.score(source[chronological[600000:]]))
            pair[name]["full"]["cache_request_hit_1GiB"] = cache(source)
            if name=="conditional" and seed==1729:
                dst=a.out/a.case/"conditional"
                dst.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(dst/"trace.npz",generated=out,fields=fields,id_values=ids)
                save(dst/"result.json",dict(config=record["config"], parent=str(path),
                                            decoder="four train-time bins; conditional unit/op/size/address ranks"))
        result["comparisons"][seed]=pair
    save(a.out/a.case/"audit.json",result)


def train_command(a, trim, out):
    schema, src, _ = CASES[a.case]
    return [sys.executable, str(HERE/"src/accurate.py"), "--schema",schema,"--input",str(HERE/src),
            "--output",str(out),"--device","cpu","--records","60000","--epochs","12","--steps","10",
            "--batch","100","--split-steps","60","--width","32","--g-rounds","3","--threads","2",
            "--updates","48","--seed","1729","--split-seed","1204","--generate","60000",
            "--discriminator-feedback","--normal-generator-output","--eval-rows","1024",
            "--trim-training-windows",str(trim)]


def score_training(a):
    schema, src, _ = CASES[a.case]
    p, fields, ids=read_trace(HERE/src,schema,PREFIX)
    i,v=partitions()
    panel=KernelPanel(p[i],p[v],fields.index("opcode"))
    fp=hashlib.sha256(p.astype("<f8").tobytes()).hexdigest()
    res={}
    for name in ("untrimmed","trimmed"):
        path=a.out/a.case/name
        x,j=load_artifact(path,fields,ids,fp)
        res[name]=dict(raw=panel.score(x), conditional=panel.score(decode(x,p[i],fields)),
                       train_rows=j["train_rows"],training_seconds=j["train_seconds"])
    save(a.out/a.case/"cleaning.json",res)


def main(a):
    if a.worker=="audit":
        return audit(a)
    if a.worker=="score":
        return score_training(a)
    a.out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    jobs=[]
    def run(label,cmd,minutes):
        left=started+a.minutes*60-time.monotonic()
        if left<=5:
            jobs.append(dict(label=label,status="budget_exhausted"))
            return False
        tick=time.monotonic()
        with (a.out/(label+".log")).open("w",encoding="utf-8") as log:
            try:
                status=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,
                                      timeout=min(left-3,minutes*60),check=False).returncode
            except subprocess.TimeoutExpired:
                status="timeout"
        jobs.append(dict(label=label,status=status,seconds=round(time.monotonic()-tick,2)))
        save(a.out/"timing.json",dict(seconds=round(time.monotonic()-started,2),jobs=jobs))
        print(jobs[-1],flush=True)
        return status==0
    def worker(name, stage):
        return [sys.executable,__file__,"--worker",stage,"--case",name,"--runs",str(a.runs),"--out",str(a.out)]
    for name in CASES:
        run(name+"-audit",worker(name,"audit"),8)
    # An explicit paired intervention on OLTP, the Fig.7 workload.
    a.case="Financial1"
    for name,trim in (("untrimmed",0),("trimmed",0.001)):
        run(a.case+"-"+name,train_command(a,trim,a.out/a.case/name),24)
    if all((a.out/a.case/n/"result.json").is_file() for n in ("untrimmed","trimmed")):
        run(a.case+"-score",worker(a.case,"score"),3)
    save(a.out/"timing.json",dict(seconds=round(time.monotonic()-started,2),jobs=jobs))
    return int(any(j["status"]!=0 for j in jobs))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--worker",choices=["audit","score"])
    parser.add_argument("--case",choices=CASES)
    parser.add_argument("--minutes",type=float,default=100)
    args=parser.parse_args()
    if not 0 < args.minutes <= 150 or (args.worker and not args.case):
        parser.error("require 0 < minutes <= 150 and a case for a worker")
    sys.exit(main(args))
