#!/usr/bin/env python3
"""Prepare or resume every available method/policy/capacity file-I/O case."""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import current_field_result, FIELDS, save_json, sha256
from physical_replay import ALL_METHODS, DATASETS, POLICIES, RATIO, trace_info
from process_guard import terminate_tree

RATIOS = [.02, .04, .06, .08, .10]
CAMPAIGN_SECONDS = 4 * 3600


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def folder(case):
    suffix = f'{case["dataset"]}/{case["method"]}'
    if case['ratio'] == RATIO:
        return ROOT / f'results/physical/object/{suffix}/{case["policy"]}'
    return ROOT / f'results/physical/object-capacities/{suffix}/{case["capacity_objects"]}/{case["policy"]}'


def complete(case):
    path = folder(case) / 'result.json'
    if not path.exists():
        return False
    result = json.loads(path.read_text())
    expected = {key: case[key] for key in ['dataset', 'method', 'policy', 'capacity_objects']}
    expected.update(source_sha256=case['source_sha256'], reference_sha256=case['reference_sha256'],
                    binary_sha256=case['binary_sha256'], requests=10000)
    return (result.get('completed') and all(result.get(k) == v for k, v in expected.items())
            and (path.parent / 'latencies.csv').exists()
            and sha256(path.parent / 'latencies.csv') == result['latencies_sha256'])


def make_plan():
    cases, missing = [], []
    binary_hash = sha256(ROOT / 'build/cache_replay_io')
    traces = []
    for dataset in DATASETS:
        reference_hash = sha256(ROOT / f'data/processed/{dataset}.csv')
        for method in ALL_METHODS:
            try:
                path, unique, keys, _ = trace_info(dataset, method)
            except (FileNotFoundError, ValueError) as error:
                missing.append({'dataset': dataset, 'method': method, 'reason': str(error)})
                continue
            traces.append({'dataset': dataset, 'method': method, 'backend_bytes': len(unique) * 4096})
            capacities = {}
            for ratio in RATIOS:
                capacity = trace_info(dataset, method, ratio)[3]
                capacities.setdefault(capacity, ratio)
            for capacity, ratio in capacities.items():
                for policy in POLICIES:
                    case = {'dataset': dataset, 'method': method, 'policy': policy,
                            'ratio': ratio, 'capacity_objects': capacity,
                            'source_sha256': sha256(path), 'reference_sha256': reference_hash,
                            'binary_sha256': binary_hash, 'requests': len(keys),
                            'backend_bytes': len(unique) * 4096,
                            'cache_bytes': capacity * 4096}
                    case['already_complete'] = bool(complete(case))
                    cases.append(case)
    pending = [case for case in cases if not case['already_complete']]
    count = sum(case['requests'] * 2 for case in pending)
    result = {
        'protocol': 'full_trace_readonly_object_cache_v1', 'cases': cases,
        'configuration_count': len(cases), 'complete_configurations': len(cases) - len(pending),
        'pending_configurations': len(pending), 'new_measured_requests': count // 2,
        'new_logical_reference_requests': count // 2, 'new_total_request_cases': count,
        'new_request_io_bytes_upper_bound': count // 2 * 4096 * 2,
        'new_backend_initialization_bytes': sum(case['backend_bytes'] for case in pending),
        'peak_owned_disk_bytes': max(case['backend_bytes'] + case['cache_bytes'] for case in cases),
        'estimated_measured_seconds': [count // 2 * .0003, count // 2 * .0017],
        'maximum_worker_seconds': 100, 'maximum_configuration_seconds': 120,
        'maximum_campaign_seconds': CAMPAIGN_SECONDS,
        'resume_after_campaign_timeout': True,
        'missing_method_datasets': missing,
        'authorization_required': count > 1000000,
        'scope': 'All materialized upstream and neural methods, six policies and five capacities. '
                 'One record remains one read-only 4KiB object; exact paper protocol remains unproven. '
                 'Previously verified cases are reused; no empirical latency is fabricated.',
    }
    save_json(ROOT / 'results/physical/full-plan.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}, indent=2), flush=True)
    return result


def verify_case(case):
    path = folder(case)
    result = json.loads((path / 'result.json').read_text())
    if not complete(case):
        raise ValueError(f'Case source/hash/output changed: {path}')
    values = pd.read_csv(path / 'latencies.csv')
    if (len(values) != 10000 or values.request.tolist() != list(range(10000))
            or not values.hit.isin([0, 1]).all() or not values.latency_ns.gt(0).all()
            or int(values.hit.sum()) != result['hits']
            or int(values.latency_ns.sum()) != result['total_measured_latency_ns']):
        raise ValueError(f'Raw observations disagree with summary: {path}')
    return {key: result[key] for key in ['dataset', 'method', 'policy', 'capacity_objects',
            'requests', 'hits', 'hit_ratio', 'mean_latency_ms', 'median_latency_ms', 'p95_latency_ms']}


def collect():
    plan = make_plan()
    rows = [verify_case(case) for case in plan['cases'] if complete(case)]
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / 'results/physical/full-summary.csv', index=False)
    save_json(ROOT / 'results/physical/full-audit.json', {
        'verified_configurations': len(rows), 'required_available_configurations': plan['configuration_count'],
        'verified_measured_requests': sum(row['requests'] for row in rows),
        'all_available_configurations_complete': len(rows) == plan['configuration_count'],
        'all_paper_methods_available': not plan['missing_method_datasets'],
        'paper_protocol_equivalence': False, 'missing_method_datasets': plan['missing_method_datasets'],
    })
    print(f'Full-grid audit: {len(rows)}/{plan["configuration_count"]} available cases.', flush=True)


def run(args):
    plan = make_plan()
    authorization_path = ROOT / 'evidence/full-cache-resource-authorization.json'
    if plan['authorization_required']:
        if not authorization_path.exists():
            raise SystemExit('Full resource plan is ready; explicit approval for its request budget is still required.')
        approval = json.loads(authorization_path.read_text())
        if (approval.get('human_approved') is not True or not approval.get('human_message')
                or approval.get('maximum_request_cases', 0) < plan['new_total_request_cases']
                or approval.get('maximum_campaign_seconds', 0) < CAMPAIGN_SECONDS
                or approval.get('protocol') != plan['protocol']):
            raise SystemExit('The saved human approval does not cover the full cache request budget.')
    status = ROOT / 'logs/full-cache-status.json'
    if status.exists():
        previous = json.loads(status.read_text())
        proc = Path(f'/proc/{previous.get("supervisor_pid", 0)}/cmdline')
        if proc.exists() and 'full_cache_campaign.py' in proc.read_bytes().decode(errors='replace'):
            raise SystemExit('Full-cache campaign is already active.')
    if args.launch:
        with (ROOT / 'logs/full-cache-supervisor.log').open('a') as log:
            child = subprocess.Popen([sys.executable, str(ROOT / 'scripts/bounded.py'),
                                     '--seconds', str(CAMPAIGN_SECONDS), '--',
                                     sys.executable, __file__, 'run'], cwd=ROOT,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        print(f'Started approved full-cache campaign PID={child.pid}', flush=True)
        return
    state = {'state': 'running', 'supervisor_pid': os.getpid(), 'started': now(),
             'planned_configurations': plan['configuration_count'], 'tasks': []}
    save_json(status, state)
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    deadline = time.monotonic() + CAMPAIGN_SECONDS
    for case in plan['cases']:
        if time.monotonic() >= deadline:
            state['state'] = 'campaign_timeout'
            break
        if complete(case):
            continue
        name = f'{case["dataset"]}-{case["method"]}-{case["capacity_objects"]}-{case["policy"]}'
        task = {'name': name, 'state': 'running', 'started': now()}
        state['tasks'].append(task)
        command = [sys.executable, 'scripts/physical_replay.py', 'case', '--dataset', case['dataset'],
                   '--method', case['method'], '--policy', case['policy'],
                   '--capacity-ratio', str(case['ratio'])]
        with (ROOT / 'logs' / f'full-cache-{name}.log').open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            task['pid'] = child.pid
            save_json(status, state)
            try:
                code = child.wait(timeout=min(120, max(.1, deadline - time.monotonic())))
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                task['remaining_descendants'] = terminate_tree(child.pid)
                child.wait()
                code = 124
        task.update(state='complete' if code == 0 else 'failed', returncode=code, finished=now())
        save_json(status, state)
        if code:
            state['state'] = 'incomplete'
            break
    else:
        state['state'] = 'complete'
    state['finished'] = now()
    save_json(status, state)
    collect()


def main():
    def cancelled(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, cancelled)
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['plan', 'run', 'collect'])
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args()
    if args.action == 'plan':
        make_plan()
    elif args.action == 'collect':
        collect()
    else:
        run(args)


if __name__ == '__main__':
    main()
