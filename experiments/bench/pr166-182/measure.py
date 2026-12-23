from pathlib import Path
import os, statistics, subprocess, re, time, sys, json
root=Path(__file__).resolve().parent
dirs={'A': Path('/Users/USER/.codex/worktrees/splash-182-base/splash-m2'), 'B': Path('/Users/USER/.codex/worktrees/splash-182-columns/splash-m2')}
model=Path('/Users/USER/Library/Application Support/Splash/models/.resolved/45f4a0a9a60ad961cbf2d8bda7a6bcc08c6c331bd6bedd2803d7574e27a63843')
common='--widths 1 --kv-format int8 --prompt-tokens 2048 --verify-rows all --attribute off --activations bf16'.split()
def run(cmd, cwd, name, env=None):
    f=root/(name+'.log')
    print(time.strftime('%T'), name,flush=True)
    with f.open('w') as out:
        proc=subprocess.run(cmd,cwd=cwd,stdout=out,stderr=subprocess.STDOUT,env=env)
    txt=f.read_text()
    if proc.returncode:
        print(txt[-1600:],flush=True)
        raise SystemExit(proc.returncode)
    return txt
def profile(v, name, mode, trace=False):
    w=dirs[v]
    binary=root/('trace-'+v) if trace else w/'build/engine-tests/decode-profile'
    return run([binary,w/'build/splash.metallib',model,*common,*mode.split()],w,name)
def ids():
    text=(dirs['A']/'dev/benchmarks/decode_profile.mm').read_text()
    assert text==(dirs['B']/'dev/benchmarks/decode_profile.mm').read_text()
    for anchor,new in [('    for (const uint32_t token : results[index].outputTokens)\n', '    for (const uint32_t token : results[index].outputTokens)\n      std::fprintf(stderr, "trace-token %u\\n", token);\n'),('        answerCycles.clear();\n','        std::fprintf(stderr, "begin-trace\\n");\n')]:
        assert text.count(anchor)==1
        text=text.replace(anchor,new+anchor)
    src=root/'trace.mm'
    src.write_text(text)
    for v,w in dirs.items():
        run(['xcrun','-sdk','macosx','clang++','-std=c++20','-O2','-Wall','-Wextra','-Werror','-Iruntime','-Idev','-Idev/benchmarks','-mmacosx-version-min=26.4','-fobjc-arc',src,'build/engine/metal/MetalBackendInstrumented.o','build/engine/model/RuntimeInstrumented.o','build/engine/libsplash.a','-framework','Foundation','-framework','Metal','-framework','IOKit','-framework','IOSurface','-o',root/('trace-'+v)],w,'trace-build-'+v)
    for name,mode in [('chat','--prompt chat --cycles 48 --plain 1'),('counting','--prompt counting --cycles 128 --plain 1'),('two','--prompt chat --cycles 48 --plain 2'),('draft','--prompt chat --cycles 16')]:
        results=[]
        for v in 'AB':
            txt=profile(v,'trace-'+name+'-'+v,mode,True)
            tokens=re.findall(r'^trace-token (\d+)',txt.split('begin-trace\n')[1],re.M)
            assert tokens
            digest=re.search(r'output digest (\w+)',txt)[1]
            print(v, name, len(tokens), digest, flush=True)
            (root/(v+'-'+name+'.ids')).write_text('\n'.join(tokens)+'\n')
            results.append((tokens,digest))
        if results[0]!=results[1]:
            raise SystemExit('different '+name)
def bench():
    data=[]
    for i,v in enumerate('ABBABAAB',1):
        name=f'run-{i}-{v}'
        txt=profile(v,name,'--prompt chat --cycles 48 --plain 1 --census on --census-cycles 8')
        digest=re.search(r'output digest (\w+)',txt)[1]
        cycle=float(re.search(r'median fused gpu ([\d.]+) ms',txt)[1])
        parts=re.findall(r'^(gguf_column_l(?:_ordered)?)\s+(\d+)\s+([\d.]+)\s+([\d.]+)',txt,re.M)
        assert len(parts)==1 and parts[0][0]==('gguf_column_l' if v=='A' else 'gguf_column_l_ordered') and parts[0][1]=='81', parts
        data.append(dict(run=i,arm=v,digest=digest,cycle_ms=cycle,projection_ms=float(parts[0][3])))
        print(data[-1],flush=True)
        (root/'timing.json').write_text(json.dumps(data,indent=2))
    assert len({r['digest'] for r in data})==1
    for key in ('cycle_ms','projection_ms'):
        a,b=[statistics.mean([r[key] for r in data if r['arm']==v]) for v in 'AB']
        print(key, a,b,'time delta %',100*(b/a-1),'speedup %',100*(a/b-1),'inverse',1000/a,1000/b)
def checks():
    w=dirs['B']
    for name, args, env in [
        ('ordered','gguf-projection build/engine-tests/production-and-test.metallib',dict(GGUF_PROJECTION_ONLY='ordered')),
        ('column-valid','gguf-projection build/engine-tests/production-and-test.metallib',dict(GGUF_PROJECTION_ONLY='column,ordered',MTL_SHADER_VALIDATION='1')),
        ('qwen4-exact','qwen4-kernels build/splash.metallib bitwise',{}),
        ('qwen4-valid','qwen4-kernels build/splash.metallib',dict(MTL_SHADER_VALIDATION='1')),
        ('selection','kernel-selection --library build/splash.metallib dev/tests/engine/kernel_selection_golden.txt',dict(MTL_SHADER_VALIDATION='1')),
        ('linear','linear-plan --cpu',{})]:
        txt=run(('build/engine-tests/'+args).split(),w,name,dict(os.environ,**env))
        print(txt.splitlines()[-1],flush=True)
for stage in sys.argv[1:]:
    {'trace':ids,'bench':bench,'checks':checks}[stage]()
