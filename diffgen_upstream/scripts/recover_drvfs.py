#!/usr/bin/env python3
"""Mount the host's existing F: volume at a project-only WSL path."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import save_json
from process_guard import terminate_tree


def invoke(command,seconds=40):
    child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    try:out,err=child.communicate(timeout=seconds)
    except subprocess.TimeoutExpired:
        remaining=terminate_tree(child.pid);child.communicate()
        raise RuntimeError(f'bounded mount helper timed out; survivors={remaining}')
    def decode(data):
        encoding='utf-16' if data.startswith((b'\xff\xfe',b'\xfe\xff')) else ('utf-16-le' if b'\0' in data else 'utf-8')
        return data.decode(encoding,errors='replace').strip()
    return child.returncode,decode(out),decode(err)


def main():
    target=ROOT/'scratch/host-usb'
    target.mkdir(parents=True,exist_ok=True)
    result={'target':str(target),'source':'F:','mounted':False,'persistent_configuration_changed':False}
    try:
        powershell='/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'
        script="$j=Start-Job -ScriptBlock {[System.IO.Directory]::Exists('F:\\')}; if (Wait-Job $j -Timeout 15) {Receive-Job $j} else {Stop-Job $j; Write-Output 'TIMEOUT'}; Remove-Job $j"
        rc,out,err=invoke([powershell,'-NoLogo','-NoProfile','-NonInteractive','-Command',script],30)
        result.update(native_directory_accessible=out.lower()=='true',native_probe_error=err)
        if rc or out.lower()!='true':raise RuntimeError('Host F: directory is not accessible; do not mount or relabel the local filesystem')
        rc,out,err=invoke(['findmnt','--json','--mountpoint',str(target)],10)
        if rc:
            if any(target.iterdir()):raise RuntimeError('Project mount target is not empty')
            distro=os.environ.get('WSL_DISTRO_NAME')
            if not distro:
                wsl='/mnt/c/Windows/System32/wsl.exe'
                rc,names,err=invoke([wsl,'--list','--running','--quiet'],10)
                if rc:raise RuntimeError('Cannot enumerate running WSL distributions: '+err)
                candidates=[n.strip() for n in names.splitlines() if n.strip()]
                if len(candidates)>4:raise RuntimeError('More than four running WSL distributions; refusing a broad probe')
                machine_id=Path('/etc/machine-id').read_text().strip()
                for name in candidates:
                    rc,identity,err=invoke([wsl,'--distribution',name,'--user','root','--','/usr/bin/timeout','--kill-after=2s','5s','cat','/etc/machine-id'],8)
                    if rc==0 and identity==machine_id:
                        distro=name
                        break
                if not distro:raise RuntimeError('No running WSL distribution matches this machine-id')
            result['distribution']=distro
            # The owning Windows account can select root in its own WSL distro.
            # This mounts only an existing volume at our empty project path;
            # it does not change partitions, existing mountpoints or fstab.
            command=['/mnt/c/Windows/System32/wsl.exe','--distribution',distro,'--user','root','--',
                '/usr/bin/timeout','--kill-after=3s','20s','/usr/bin/mount','-t','drvfs','-o',
                f'uid={os.getuid()},gid={os.getgid()}','F:',str(target)]
            rc,out,err=invoke(command,40)
            result.update(mount_returncode=rc,mount_output=out,mount_error=err)
            if rc:raise RuntimeError('Project-only drvfs mount failed')
            rc,out,err=invoke(['findmnt','--json','--mountpoint',str(target)],10)
        info=json.loads(out)['filesystems'][0]
        if info['source'].replace('\\','').upper()!='F:':raise RuntimeError('Mounted source is not the inventoried F: volume')
        result.update(mounted=True,mount=info,available_bytes=os.statvfs(target).f_bavail*os.statvfs(target).f_frsize)
    except Exception as error:
        result['error']=str(error)
    save_json(ROOT/'evidence/drvfs-recovery.json',result)
    print(json.dumps(result,indent=2))
    if not result['mounted']:raise SystemExit(1)


if __name__=='__main__':main()
