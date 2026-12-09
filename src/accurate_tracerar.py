"""Run original TraceRAR analyze/regenerate against one Accurate input."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from accurate import read_trace, split_trace
from bounded_run import bounded


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        while b := f.read(1024**2):
            h.update(b)
    return h.hexdigest()


def execute(c):
    original, fields, _ = read_trace(c.input,c.schema,c.records)
    split = SimpleNamespace(split="windows", steps=c.steps, split_seed=c.split_seed,
                            split_steps=c.split_steps, train_fraction=c.train_fraction)
    training, _ = split_trace(original, split)
    offset, op, size, timestamp = (fields.index(k) for k in ("offset","opcode","size","timestamp"))
    training = training[np.argsort(training[:,timestamp],kind="stable")]
    start = training[0,timestamp]
    sector = 512
    ratio = 1 if c.schema=="spc" else sector
    out = c.output.resolve()
    work = out/"work"
    work.mkdir(parents=True,exist_ok=False)
    (out/"result").mkdir()
    dummy = work/"dummy.bin"
    dummy.write_bytes(bytes(4096))
    trace = work/"input.csv"
    config = work/"cfg.csv"
    with trace.open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("#DUMP_OFFSET.I,ELAPSED_USECS.D,ELAPSED_TICKS.I,CMD.S,INFLIGHT_IOS.I,TS.I,SEQID.I,"
                   "LUN_SSID.I,OP.I,PHASE.I,LBA.I,NBLKS.I,LATENCY_TICKS.I,HOST_ID.I,HOST_LUN.I,LATENCY_USECS.D".split(","))
        for i,r in enumerate(training):
            write = int(r[op])
            byte_offset, byte_size = int(r[offset]) * (sector // ratio), int(r[size])
            sectors = (byte_offset % sector + byte_size + sector - 1) // sector
            w.writerow([0,f"{(r[timestamp]-start)*1e6:.6f}",0,"WR" if write else "RD",0,0,i,6,
                        write,0,byte_offset//sector,sectors,0,0,0,0])
    with config.open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("#LUN_SSID.I,START_OFFSET.I,RANGE_NBYTES.I,NREQS.I,OFFSET_SHIFT.I,OFFSET_SCALE.D,"
                   "IOSIZE_SCALE.D,START_USECS.I,NUM_USECS.I,SLACK_SCALE.D,AWAIT_REPLY.I,FILE.S".split(","))
        w.writerow([6,0,2**60,len(training),0,1,1,0,2**60,1,1,str(dummy)])
    command=[str(c.binary.resolve()),"-rar","4","-reg",str(len(training)+c.generate+1),
             "-c","2.4","-cfg",str(config),"-nt","1",str(trace)]
    cmd=["/bin/bash","-c",'cd "$1" && shift && exec "$@"',"tracerar-analysis",str(work),*command]
    with (out/"upstream.log").open("w") as log:
        rc=bounded(cmd,c.timeout,log)
    if rc:
        raise RuntimeError(f"TraceRAR exit {rc}; inspect {out/'upstream.log'}")
    expected=len(training)+c.generate
    new=work/"newtrace.csv"
    result=[]
    with new.open(newline="") as f:
        reader=csv.DictReader(f)
        count=0
        for count,row in enumerate(reader,1):
            if count > expected+3:
                raise ValueError("unexpectedly large upstream output")
            if len(training)<count<=expected:
                result.append((start+float(row["ELAPSED_USECS.D"])/1e6,int(row["OP.I"]),
                               int(row["LBA.I"])*ratio,int(row["NBLKS.I"])*sector))
    if len(result) != c.generate:
        raise ValueError(f"TraceRAR produced only {len(result)} new records")
    result=np.asarray(result)
    summary=dict(schema=c.schema, mode="RAR=4 analyze and generate; no block device replay",
                 source_commit="ae16542e65effcb064b86cb95db2d379be01547f",
                 binary_sha256=digest(c.binary), upstream_sha256=digest(new),
                 analysis_compatibility_note="supplied binary skips replay-only startup checks",
                 original_rows=c.records, training_rows=len(training), raw_output_rows=count,
                 copied_input_rows_removed=len(training), generated_rows=len(result),
                 write_fraction=float(result[:,1].mean()), mean_size=float(result[:,3].mean()),
                 monotonic_timestamps=bool(np.all(np.diff(result[:,0])>=0)),
                 volume_scope="source units merged into one common TraceRAR volume",
                 fields=["timestamp","opcode","offset","size"],
                 config=dict(input=str(c.input), schema=c.schema, records=c.records, steps=c.steps,
                             split="windows", split_steps=c.split_steps, split_seed=c.split_seed,
                             train_fraction=c.train_fraction,
                             timeout=c.timeout), command=command)
    if not (np.isfinite(result).all() and np.isin(result[:,1],[0,1]).all()):
        raise ValueError("invalid generated operation or value")
    np.savez_compressed(out/"trace.npz", generated=result, fields=summary["fields"])
    (out/"result.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("input","output","binary"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--schema",choices=("spc","systor","k5"),required=True)
    p.add_argument("--records",type=int,default=60000)
    p.add_argument("--generate",type=int,default=1000000)
    p.add_argument("--train-fraction",type=float,default=.8)
    p.add_argument("--steps",type=int,default=12)
    p.add_argument("--split-steps",type=int,default=0,
                   help="Held-out block size shared with other methods")
    p.add_argument("--split-seed",type=int,default=1204)
    p.add_argument("--timeout",type=int,default=300)
    a=p.parse_args()
    if not (0<a.steps<a.records and 1<=a.generate<=1000000 and 0<a.train_fraction<1 and a.timeout>0
            and 0 <= a.split_steps <= a.records and a.split_steps % a.steps == 0):
        p.error("invalid trace sizes or split")
    execute(a)
