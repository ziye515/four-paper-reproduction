#!/usr/bin/env python3
"""Isolated analysis-only startup compatibility; preserve upstream sources."""
import difflib
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
upstream=ROOT/'third_party/TraceRAR/Linux_x86'
original=upstream/'c'
schema=upstream/'build'
work=ROOT/'build/tracerar-analysis-src'
work.mkdir(parents=True,exist_ok=True)
for p in original.iterdir():
    if p.suffix in ['.cc','.h']:
        shutil.copy2(p,work/p.name)
source=(original/'hfplayer.cc').read_text()
modified=source.replace('if(check_hyperthreading())',
    'if((RAR == 1 || RAR == 3 || RAR == 5) && check_hyperthreading())')
modified=modified.replace('    set_interrupt_affinity();',
    '    if (RAR == 1 || RAR == 3 || RAR == 5) set_interrupt_affinity();')
if modified==source:
    raise RuntimeError('expected startup locations not found')
(work/'hfplayer.cc').write_text(modified)
(work.parent/'tracerar-analysis-compat.patch').write_text(''.join(difflib.unified_diff(source.splitlines(True),modified.splitlines(True),
                                  fromfile='upstream/hfplayer.cc',tofile='analysis-compat/hfplayer.cc')))
# Upstream's Makefile uses a debug build without optimization. Several legacy
# int functions have no return statement; optimizing that UB changes execution.
# Match its original -O0/debug build instead of silently adding -O2.
cmd=['g++','-std=gnu++11','-O0','-g','-fpermissive','-w','-I',str(work),'-I',str(schema),
     *[str(work/n) for n in ['hfplayer.cc','HFParsed.cc','HFPlayerUtils.cc','hfcore.cc']],
     str(schema/'libIOLogDumpSchema.cc'),'-o',str(ROOT/'build/tracerar-analysis'),'-laio','-lrt','-lpthread']
# Compilation is itself bounded in its own session and process group.
subprocess.run([sys.executable,str(ROOT/'scripts/bounded.py'),'--',*cmd],check=True)
print('Built tracerar-analysis: only replay-specific startup operations gated on replay modes. Generator/analysis source unchanged.')
