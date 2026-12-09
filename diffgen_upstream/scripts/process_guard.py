"""Terminate only a command's process tree, including new-session descendants."""
import os
import signal
import subprocess
import time


def snapshot():
    text=subprocess.check_output(['ps','-axo','pid,ppid,pgid,stat,args'],text=True)
    rows={}
    for line in text.splitlines()[1:]:
        fields=line.strip().split(None,4)
        if len(fields)==5:
            pid,ppid,pgid=map(int,fields[:3])
            rows[pid]={'pid':pid,'ppid':ppid,'pgid':pgid,'stat':fields[3],'command':fields[4]}
    return rows


def terminate_tree(root_pid, grace=3):
    before=snapshot()
    descendants={root_pid}
    changed=True
    while changed:
        changed=False
        for pid,row in before.items():
            if row['ppid'] in descendants and pid not in descendants:
                descendants.add(pid)
                changed=True
    groups={before[p]['pgid'] for p in descendants if p in before}
    groups.add(root_pid)  # Every guarded root is started in its own session.
    groups.discard(os.getpgrp())
    for sig in [signal.SIGTERM,signal.SIGKILL]:
        for group in groups:
            try: os.killpg(group,sig)
            except (ProcessLookupError,PermissionError): pass
        for pid in descendants:
            if pid==os.getpid(): continue
            try: os.kill(pid,sig)
            except (ProcessLookupError,PermissionError): pass
        if sig==signal.SIGTERM:
            time.sleep(grace)
    after=snapshot()
    # Checking the recorded groups also catches members reparented to PID 1.
    survivors=[row for pid,row in after.items()
               if (pid in descendants or row['pgid'] in groups) and not row['stat'].startswith('Z')]
    return survivors
