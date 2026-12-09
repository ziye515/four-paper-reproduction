#!/usr/bin/env python3
"""Read-only inventory of WSL mounts and host media; never opens raw disks."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import save_json
from process_guard import terminate_tree


def invoke(command, seconds=40):
    child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    try:
        out,err=child.communicate(timeout=seconds)
    except subprocess.TimeoutExpired:
        remaining=terminate_tree(child.pid)
        child.communicate()
        raise RuntimeError(f'read-only inventory timed out; survivors={remaining}')
    if child.returncode:
        raise RuntimeError(err.decode(errors='replace')[-2000:])
    return out.decode('utf-8-sig',errors='replace').strip()


def main():
    result={'read_only':True,'raw_disk_access':False}
    exe=Path('/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe')
    if exe.exists():
        # Windows job has its own timeout, including the interop child process.
        script="""$j=Start-Job -ScriptBlock {
          @{physical_disks=@(Get-PhysicalDisk | Select-Object DeviceId,FriendlyName,MediaType,SpindleSpeed,BusType,Size);
            disk_models=@(Get-CimInstance Win32_DiskDrive | Select-Object Index,Model,InterfaceType,MediaType,Size);
            partitions=@(Get-Partition | Select-Object DiskNumber,PartitionNumber,DriveLetter,Size,Type);
            volumes=@(Get-Volume | Where-Object DriveLetter | Select-Object DriveLetter,DriveType,FileSystem,Size,SizeRemaining)} | ConvertTo-Json -Depth 4 -Compress
        }; if (Wait-Job $j -Timeout 25) {Receive-Job $j} else {Stop-Job $j; Write-Output '{"query_timeout":true}'}; Remove-Job $j"""
        result['windows']=json.loads(invoke([str(exe),'-NoLogo','-NoProfile','-NonInteractive','-Command',script]))
    result['mounts']=json.loads(invoke(['findmnt','--json','--output','TARGET,SOURCE,FSTYPE','--types','9p,drvfs,ext4']))
    result['interpretation']='MediaType=Unspecified is not proof of HDD. Do not infer rotation type solely from an external-drive product name.'
    save_json(ROOT/'evidence/storage-inventory.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
