#!/usr/bin/env python3
import subprocess as sp, time, re, sys, json, os
from pathlib import Path
out=Path(__file__).resolve().parent
model,=(Path.home()/'Library/Application Support/Splash/models/.resolved').glob('d59f*')
args='--widths 1 --kv-format int8 --prompt-tokens 2048 --cycles 48 --verify-rows all --attribute off --census on --census-cycles 8 --activations bf16 --step-log on'.split()
def busy(exclude=None):
    rows=sp.check_output(['ps','-A','-o','pid=,comm='],text=True).splitlines()
    names='decode-profile gguf-moe gguf-projection qwen4-kernels gguf-moe-benchmark kernel-selection splash-engine splash llama-server ollama-runner trace-base trace-fixed trace-before trace-combined'.split()
    return [l.strip() for l in rows if l.split() and int(l.split()[0])!=exclude and Path(l.split(None,1)[1]).name in names]
def sample():
    data=sp.check_output(['ioreg','-r','-c','AGXAccelerator','-l'],text=True)
    return int(re.search(r'"Device Utilization %"=(\d+)', data)[1])
def run(tag,v,n):
    log=out/'runs'/(tag+'-'+v+'.log')
    log.parent.mkdir(exist_ok=True)
    if log.exists():
        if 'fused census:' in log.read_text():
            print('already measured',tag,v,flush=True)
            return
        raise FileExistsError(log)
    cmd=[str(out/v/'decode-profile'),str(out/v/'splash.metallib'),str(model),*args,'--step-rows',str(n)]
    for t in range(1,31):
        if log.with_suffix('.overlap'+str(t)).exists(): continue
        start=time.monotonic()
        while busy() or (gpu:=sample())>=45:
            if time.monotonic()-start>1800: raise RuntimeError('busy '+str(busy()))
            time.sleep(2)
        print(time.strftime('%H:%M:%S'),tag,v,'gpu',gpu,'attempt',t,flush=True)
        seen=set()
        with log.open('w') as f:
            p=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT)
            while p.poll() is None:
                seen.update(busy(p.pid))
                time.sleep(.45)
        raw=log.read_text()
        if p.returncode:
            print(raw[-1200:])
            raise RuntimeError(p.returncode)
        if seen:
            print('overlap',seen,flush=True)
            log.rename(log.with_suffix('.overlap'+str(t)))
            continue
        for line in raw.splitlines():
            if 'median fused gpu' in line or 'digest ' in line or 'fused census:' in line: print(line,flush=True)
        return
    raise RuntimeError('GPU busy')
for item in sys.argv[1:]:
    tag,order=item.split(':')
    for v in order: run(tag,v,int(tag.split('-')[0]))

