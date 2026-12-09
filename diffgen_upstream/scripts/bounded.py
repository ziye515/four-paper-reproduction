#!/usr/bin/env python3
"""Bound a diagnostic command and kill its complete process group on timeout."""
import argparse
import os
import signal
import subprocess
import sys
import time
from process_guard import terminate_tree

p = argparse.ArgumentParser()
p.add_argument('--seconds', type=int, default=120)
p.add_argument('command', nargs=argparse.REMAINDER)
a = p.parse_args()
cmd = a.command[1:] if a.command[:1] == ['--'] else a.command
if not cmd:
    p.error('command required')
proc = subprocess.Popen(cmd, start_new_session=True)
try:
    rc = proc.wait(timeout=a.seconds)
except (subprocess.TimeoutExpired, KeyboardInterrupt):
    print(f'Terminating process group {proc.pid}', file=sys.stderr, flush=True)
    remaining=terminate_tree(proc.pid)
    proc.wait()
    print('Remaining live descendants/group members: ' + str(remaining), file=sys.stderr)
    sys.exit(124)
sys.exit(rc)
