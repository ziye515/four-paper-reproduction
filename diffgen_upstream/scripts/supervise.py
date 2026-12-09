#!/usr/bin/env python3
"""Persistent, sequential experiment queue. Each worker has its own PGID.

No worker is allowed over 120 seconds. Epoch checkpoints can be resumed by
rerunning the queue. Terminal status and live PIDs are persisted atomically.
Use status.json only as a locator; check the actual PID before assuming a job
is still running. A local SSH timeout does not imply a remote job stopped.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from process_guard import terminate_tree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import save_json


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=['baleen', 'rocksdb'])
    p.add_argument('--phase', choices=['data','main','systor','original','tracerar','evaluate','sweeps','baseline-deps','review','original-length','physical','finalize','publication'], default='main')
    p.add_argument('--tasks',nargs='+',help='Select a subset of named tasks; preserve phase order')
    a = p.parse_args()
    os.chdir(ROOT)
    python = str(ROOT / 'env/bin/python')
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT / 'src'), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    tasks = []
    if a.phase=='publication':
        tasks += [('publication-length-collect',[python,'scripts/generation_sweeps.py','collect'],None),
                  ('publication-output-audit',[python,'scripts/audit_outputs.py'],None),
                  ('publication-full-cache-plan',[python,'scripts/full_cache_campaign.py','collect'],None),
                  ('publication-utility',[python,'scripts/utility_tables.py'],None),
                  ('publication-claims',[python,'scripts/claim_assessment.py'],None),
                  ('publication-figures',[python,'scripts/make_figures.py'],None),
                  ('publication-summary',[python,'scripts/summarize.py'],None)]
    elif a.phase=='finalize':
        tasks += [('final-baseline-readiness',[python,'scripts/baseline_readiness.py'],None),
                  ('final-output-audit',[python,'scripts/audit_outputs.py'],None),
                  ('final-physical-collect',[python,'scripts/physical_replay.py','collect'],None),
                  ('final-summary',[python,'scripts/summarize.py'],None)]
    elif a.phase=='physical':
        tasks.append(('physical-plan',[python,'scripts/physical_replay.py','plan'],None))
        for ds in ['baleen','rocksdb','systor']:
            for method in ['Real','DiffGen']:
                for policy in ['FIFO','LRU','LFU','2Q','LIRS','TinyLFU']:
                    tasks.append((f'physical-{ds}-{method}-{policy}',
                                  [python,'scripts/physical_replay.py','case','--dataset',ds,'--method',method,'--policy',policy],
                                  ROOT/f'results/physical/object/{ds}/{method}/{policy}/result.json'))
        tasks += [('physical-collect',[python,'scripts/physical_replay.py','collect'],None),
                  ('physical-summary',[python,'scripts/summarize.py'],None)]
    elif a.phase=='original-length':
        for method in ['TraceRAR','TRAGEN','JEDI']:
            for length in ([5000,10000,15000,20000,25000] if method=='TraceRAR' else [5000,10000]):
                tasks.append((f'original-length-{method}-{length}',
                              [python,'scripts/original_length.py','--method',method,'--length',str(length)],
                              ROOT/f'results/sweeps/length/{method}/{length}/result.json'))
        tasks += [('original-length-collect',[python,'scripts/generation_sweeps.py','collect'],None),
                  ('original-length-audit',[python,'scripts/audit_outputs.py'],None),
                  ('original-length-summary',[python,'scripts/summarize.py'],None)]
    elif a.phase=='review':
        tasks.append(('review-recompute',[python,'-m','diffgen.experiment','recompute'],None))
        tasks.append(('review-collect',[python,'-m','diffgen.experiment','collect'],None))
        for ds in ['baleen','rocksdb','systor']:
            tasks.append((f'review-cache-{ds}',[python,'scripts/evaluate_cache.py','--dataset',ds],None))
        tasks += [('review-output-audit',[python,'scripts/audit_outputs.py'],None),
                  ('review-storage',[python,'scripts/inspect_storage.py'],None),
                  ('review-recover-drive',[python,'scripts/recover_drvfs.py'],None),
                  ('review-direct-io',[python,'scripts/check_direct_io.py','--backend-root',str(ROOT/'scratch/host-usb/DiffGen-reproduction-io')],None),
                  ('review-build-cache-io',['g++','-std=c++17','-O2','-I',str(ROOT/'third_party/CacheSim/CacheSim/src'),'scripts/cache_replay_io.cpp','-o','build/cache_replay_io'],None),
                  ('review-check-cache-io',[python,'scripts/check_cache_io.py'],None),
                  ('review-summary',[python,'scripts/summarize.py'],None)]
    elif a.phase=='baseline-deps':
        tasks.append(('baseline-pathos',[python,'-m','pip','install','--disable-pip-version-check','--timeout','20','--retries','1','pathos==0.3.4'],ROOT/'evidence/pathos-installed.json'))
        tasks.append(('stage-baleen-JEDI-deps',[python,'scripts/stage_original_generation.py','--dataset','baleen','--method','JEDI'],None))
    elif a.phase=='sweeps':
        plan=json.loads((ROOT/'configs/sweep-plan.json').read_text())
        tasks.append(('recovery-check',[python,'scripts/generation_sweeps.py','recovery-check'],ROOT/'results/sweeps/recovery-check.json'))
        tasks.append(('routing-sensitivity',[python,'scripts/generation_sweeps.py','routing'],ROOT/'results/sweeps/routing/result.json'))
        for method in plan['length_methods']:
            for n in plan['lengths']:
                tasks.append((f'length-{method}-{n}',[python,'scripts/generation_sweeps.py','length','--method',method,'--length',str(n)],ROOT/f'results/sweeps/length/{method}/{n}/result.json'))
        tasks.append(('collect-length',[python,'scripts/generation_sweeps.py','collect'],None))
        for job in plan['parameter_jobs']:
            name=job['name']
            tasks.append((f'parameter-{name}',[python,'scripts/parameter_study.py',name],ROOT/f'results/sweeps/parameters/{name}/result.json'))
        tasks.append(('collect-parameters',[python,'scripts/parameter_study.py','collect'],None))
        tasks.append(('sweep-summary',[python,'scripts/summarize.py'],None))
    elif a.phase=='evaluate':
        tasks += [('refresh-systor-manifest',['python3','scripts/prepare_data.py','systor','--source','data/raw/systor-first10000.csv'],None),
                  ('recompute',[python,'-m','diffgen.experiment','recompute'],None),
                  ('audit-main',[python,'scripts/audit_main.py'],None)]
        for ds in a.datasets:
            tasks.append((f'cache-{ds}',[python,'scripts/evaluate_cache.py','--dataset',ds],None))
        for ds in a.datasets:
            for method in ['TRAGEN','JEDI']:
                tasks.append((f'stage-{ds}-{method}',[python,'scripts/stage_original_generation.py','--dataset',ds,'--method',method],None))
        tasks.append(('summary',[python,'scripts/summarize.py'],None))
    elif a.phase=='tracerar':
        for ds in a.datasets:
            tasks.append((f'tracerar-compat-{ds}',[python,'scripts/original_baselines.py','--dataset',ds,'--method','TraceRAR','--analysis-compat'],ROOT/f'results/original/{ds}/TraceRAR/analysis-compat-result.json'))
    elif a.phase=='original':
        for ds in a.datasets:
            for method in ['TraceRAR','TRAGEN','JEDI']:
                filename='run-result.json' if method=='TraceRAR' else 'modeler-result.json'
                tasks.append((f'original-{ds}-{method}',[python,'scripts/original_baselines.py','--dataset',ds,'--method',method],ROOT/f'results/original/{ds}/{method}/{filename}'))
    elif a.phase == 'systor':
        tasks += [('systor-fetch', ['python3', 'scripts/fetch_systor.py', '--download-script', 'private/systor-download.sh'], ROOT / 'evidence/systor-download.json'),
                  ('systor-prepare', ['python3', 'scripts/prepare_data.py', 'systor', '--source', 'data/raw/systor-first10000.csv'], ROOT / 'data/processed/systor.manifest.json')]
    elif a.phase == 'data':
        for ds in a.datasets:
            tasks.append((f'data-{ds}', ['python3', 'scripts/prepare_data.py', ds], ROOT / f'data/processed/{ds}.manifest.json'))
    else:
        tasks += [('gpu', [python, 'scripts/check_gpu.py'], ROOT / 'evidence/gpu.json'),
                  ('checks', [python, 'scripts/check_implementation.py'], ROOT / 'evidence/checks-passed.json'),
                  ('classifier', [python, '-m', 'diffgen.classifier'], ROOT / 'results/classifier/classifier_metrics.json')]
        for ds in a.datasets:
            for method in ['DiffGen','Transformer','LSTM','RNN']:
                for field in ['Timestamp','ID','Size']:
                    done = ROOT / f'results/main/{ds}/{method}/{field}/result.json'
                    tasks.append((f'{ds}-{method}-{field}', [python, '-m', 'diffgen.experiment', 'field', '--dataset', ds, '--method', method, '--field', field], done))
        tasks.append(('collect', [python, '-m', 'diffgen.experiment', 'collect'], None))
    if a.tasks:
        unknown=set(a.tasks)-{t[0] for t in tasks}
        if unknown:p.error(f'unknown task names in phase {a.phase}: {sorted(unknown)}')
        tasks=[t for t in tasks if t[0] in a.tasks]
    status_path = logs / (a.phase + '-status.json')
    state = {'supervisor_pid': os.getpid(), 'started': now(), 'phase':a.phase, 'state':'running', 'tasks':[]}
    save_json(status_path, state)
    for name, cmd, done in tasks:
        can_skip=done and done.exists()
        if can_skip:
            saved=json.loads(done.read_text())
            if saved.get('returncode',0)!=0:
                can_skip=False
            if a.phase=='tracerar' and saved.get('generated_records')!=10000:
                can_skip=False
            if a.phase=='tracerar' and saved.get('evaluation_mode')!='fresh_suffix_v1':
                can_skip=False
        if can_skip:
            state['tasks'].append({'name':name, 'state':'already_complete', 'evidence':str(done.relative_to(ROOT))})
            save_json(status_path, state)
            continue
        # A failed correctness or environment gate must stop all training.
        item = {'name':name, 'state':'running', 'started':now(), 'command':cmd, 'limit_seconds':120}
        state['tasks'].append(item)
        print('START', name, flush=True)
        with (logs / (name + '.log')).open('a') as log:
            log.write('\nSTART ' + now() + '\n')
            log.flush()
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            item['pid'] = child.pid
            save_json(status_path, state)
            try:
                rc = child.wait(timeout=120)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                remaining=terminate_tree(child.pid)
                child.wait()
                item['remaining_process_group'] = remaining
                rc = 124
        item.update(returncode=rc, finished=now(), state='complete' if rc == 0 else ('timeout' if rc==124 else 'failed'))
        if rc == 0 and name == 'checks':
            save_json(done, {'passed_cases':10, 'timestamp':now()})
        if rc==0 and name=='baseline-pathos':
            save_json(done,{'installed':'pathos==0.3.4','timestamp':now()})
        save_json(status_path, state)
        print(item['state'].upper(), name, rc, flush=True)
        if rc and name in ['gpu','checks','classifier','audit-main','recovery-check','physical-plan','final-output-audit','final-physical-collect','publication-output-audit']:
            state['state']='gate_failed'
            break
    else:
        state['state'] = 'complete' if all(t['state'] in ['complete','already_complete'] for t in state['tasks']) else 'incomplete'
    state['finished'] = now()
    save_json(status_path, state)


if __name__ == '__main__':
    main()
