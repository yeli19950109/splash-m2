from pathlib import Path
import sys, subprocess,time,re,json,os,hashlib
d=Path(__file__).resolve().parent
repo=d.parents[1]
roots=Path.home()/'Library/Application Support/Splash/models/.resolved'
models={key:next(roots.glob(prefix+'*')) for key,prefix in [('O','02bb803f86'),('S','d68e6c3c48')]}
assert os.path.samefile(models['S']/'draft/model.safetensors',models['O']/'draft/model.safetensors')
common='--widths 1 --weights original --kv-format int8 --state-format fp32 --activations bf16 --expert-memory auto --ple-memory auto --attribute off --census on --census-cycles 8 --step-log on'.split()
exe=repo/'build/engine-tests/decode-profile'
def run(label,model,args):
    cmd=[str(exe),str(repo/'build/splash.metallib'),str(models[model]),*common,*map(str,args)]
    log=d/(label+'.log')
    if log.exists() and 'fused census:' in log.read_text(): return
    print(time.strftime('%T'),label,flush=True)
    (d/(label+'.json')).write_text(json.dumps(cmd,indent=2))
    with log.open('w') as out:
        p=subprocess.run(cmd,cwd=repo,stdout=out,stderr=subprocess.STDOUT)
    txt=log.read_text()
    if p.returncode or 'fused census:' not in txt:
        print(txt[-1300:],flush=True)
        raise SystemExit(1)
    print('\n'.join(l for l in txt.splitlines() if 'median fused gpu' in l or 'output digest' in l or '== prefill' in l),flush=True)
for mode in sys.argv[1:]:
    if mode in ('plain','draft'):
        for i,m in enumerate('OSSO' if mode=='plain' else 'SOOS',1):
            args=['--prompt','chat','--prompt-tokens','2048','--cycles','64','--answer-tokens','2048','--verify-rows','all']
            if mode=='plain':args+=['--plain','1']
            run(f'{mode}-{i}-{m}',m,args)
    elif mode=='long':
        prompt=d/'omlx-python.ids'
        assert len(prompt.read_text().split())==32822
        for i,m in enumerate('OSSO',1):
            run(f'{mode}-{i}-{m}',m,['--prompt',prompt,'--prompt-tokens',32822,'--cycles',48,'--answer-tokens',128,'--verify-rows','auto','--warmups','on','--warmup-widths',1])
