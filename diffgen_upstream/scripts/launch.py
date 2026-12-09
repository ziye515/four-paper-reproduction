#!/usr/bin/env python3
"""Start a durable supervisor without leaving SSH file descriptors open."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('phase', choices=['data','main','systor','original','tracerar','evaluate','sweeps','baseline-deps','review','original-length','physical','finalize','publication'])
p.add_argument('--datasets', nargs='+', default=['baleen','rocksdb'])
p.add_argument('--tasks',nargs='+',help='Run only these named tasks from the selected phase')
a = p.parse_args()
logs = root / 'logs'
logs.mkdir(exist_ok=True)
pidfile = logs / (a.phase + '.pid')
if pidfile.exists():
    pid = int(pidfile.read_text())
    cmdline = Path(f'/proc/{pid}/cmdline')
    if cmdline.exists() and 'supervise.py' in cmdline.read_bytes().decode(errors='replace'):
        raise SystemExit(f'Supervisor already running: PID {pid}')
with (logs / (a.phase + '-supervisor.log')).open('a') as log:
    command=[sys.executable,str(root/'scripts/supervise.py'),'--phase',a.phase,'--datasets',*a.datasets]
    if a.tasks:command+=['--tasks',*a.tasks]
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=root)
pidfile.write_text(str(child.pid) + '\n')
print(f'Started {a.phase}, supervisor PID={child.pid}')
