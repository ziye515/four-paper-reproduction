#!/usr/bin/env python3
"""Prepared long upstream runs; a new matching human authorization is required."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import save_json
from process_guard import terminate_tree


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=['TRAGEN', 'JEDI'], required=True)
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--authorization-file', type=Path,
                        default=ROOT / 'evidence/length-resource-authorization.json')
    args = parser.parse_args()
    plan = json.loads((ROOT / 'configs/remaining-runs.json').read_text())
    trial = next(item for item in plan['trials'] if item['method'] == args.method)
    if not args.authorization_file.exists():
        raise SystemExit('No new human authorization. Review configs/remaining-runs.json; no large run was started.')
    authorization = json.loads(args.authorization_file.read_text())
    required = {
        'human_approved': True, 'dataset': 'baleen', 'requested_records_per_run': 25000,
        'method': args.method, 'initial_objects': trial['initial_objects'],
        'memory_limit_GiB': 6, 'wall_seconds': trial['wall_seconds'],
    }
    approvals = authorization.get('approvals', [])
    matches = [entry for entry in approvals if all(entry.get(key) == value for key, value in required.items())]
    if len(matches) != 1 or not matches[0].get('human_message') or not matches[0].get('approved_at'):
        raise SystemExit('Authorization does not match this specific 25k resource exception.')
    name = 'length-large-' + args.method.lower()
    status = ROOT / 'logs' / f'{name}-status.json'
    if status.exists():
        old = json.loads(status.read_text())
        command = Path(f'/proc/{old.get("supervisor_pid", 0)}/cmdline')
        if command.exists() and 'large_length_job.py' in command.read_bytes().decode(errors='replace'):
            raise SystemExit('The separately authorized length run is already active.')
        if old.get('state') in ['complete', 'failed', 'timeout']:
            raise SystemExit('The separately authorized length attempt is terminal; do not repeat it.')
    if args.launch:
        with (ROOT / 'logs' / f'{name}-supervisor.log').open('a') as log:
            child = subprocess.Popen(
                [sys.executable, __file__, '--method', args.method, '--authorization-file',
                 str(args.authorization_file.resolve())],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        print(f'Started separately approved {args.method} 25k supervisor PID={child.pid}', flush=True)
        return
    state = {**required, 'supervisor_pid': os.getpid(), 'state': 'running', 'started': now(),
             'authorization': matches[0]}
    environment = os.environ.copy()
    environment.update(PYTHONPATH=str(ROOT / 'src'), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    command = [str(ROOT / 'env/bin/python'), 'scripts/run_staged_original.py', '--method', args.method,
               '--dataset', 'baleen', '--length', '25000', '--cpu-seconds', str(trial['wall_seconds']),
               '--max-presampled-objects', str(trial['initial_objects'])]
    with (ROOT / 'logs' / f'{name}.log').open('a') as log:
        child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        state['pid'] = child.pid
        save_json(status, state)
        try:
            returncode = child.wait(timeout=trial['wall_seconds'])
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            state['remaining_descendants'] = terminate_tree(child.pid)
            child.wait()
            returncode = 124
    state.update(returncode=returncode, finished=now(),
                 state='complete' if returncode == 0 else 'timeout' if returncode == 124 else 'failed')
    save_json(status, state)
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
