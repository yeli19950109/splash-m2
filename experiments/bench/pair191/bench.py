from pathlib import Path
import os,sys,json,subprocess,hashlib,statistics,re,time,ctypes
d=Path(__file__).resolve().parent
from models import roots
runs=d/'runs'
runs.mkdir(exist_ok=True)
def thermal():
    lib=ctypes.CDLL('/System/Library/Frameworks/Foundation.framework/Foundation')
    objc=ctypes.CDLL('/usr/lib/libobjc.A.dylib')
    ptr=ctypes.c_void_p
    for f in (objc.sel_registerName,objc.objc_getClass):
        f.argtypes=(ctypes.c_char_p,);f.restype=ptr
    msg=ctypes.CFUNCTYPE(ptr,ptr,ptr)(('objc_msgSend',objc))
    info=msg(objc.objc_getClass(b'NSProcessInfo'),objc.sel_registerName(b'processInfo'))
    k=ctypes.CFUNCTYPE(ctypes.c_long,ptr,ptr)(('objc_msgSend',objc))(info,objc.sel_registerName(b'thermalState'))
    return ('nominal','fair','serious','critical')[k]
def log(*a):print(time.strftime('%H:%M:%S'),*a,flush=True)
modes={'auto':['--warmups','on','--warmup-widths','1'],'plain':['--plain','1'],'two':['--plain','2'],'draft':['--step-rows','8']}
def bench(model,mode,v,index):
    root=roots[model]
    tag=f'{model}-{mode}-{index:02d}-{v}'
    f=runs/(tag+'.log')
    if f.exists() and 'fused census:' in f.read_text() and (runs/(tag+'.json')).exists():return
    build=d/v/'build'
    cmd=[str(build/'engine-tests/decode-profile'),str(build/'splash.metallib'),str(root),
        '--prompt','chat','--prompt-tokens','2048','--cycles','96','--answer-tokens','2048','--widths','1',
        '--kv-format','int8','--weights','auto','--activations','bf16','--state-format','fp32',
        '--expert-memory','auto','--ple-memory','auto','--verify-rows','auto' if mode=='auto' else 'all','--step-log','on',
        '--attribute','off','--census','on','--census-cycles','8',*modes[mode]]
    log('start',tag)
    start=thermal()
    if start!='nominal': raise RuntimeError('thermal state '+start)
    with f.open('w') as out:
        p=subprocess.run(cmd,cwd=d/v,stdout=out,stderr=subprocess.STDOUT,env={k:x for k,x in os.environ.items() if not k.startswith(('SPLASH_','MTL_'))})
    end=thermal()
    txt=f.read_text()
    if p.returncode or 'fused census:' not in txt:raise RuntimeError((p.returncode,txt[-1200:]))
    vals=[float(x) for x in re.search('fused gpu ms in order: (.+)',txt)[1].split()]
    assert len(vals)==96
    sha=re.search('output digest (.*)',txt)[1]
    rows=re.findall('answer cycle: .*?rows (\\d+)',txt)
    times={}
    for l in txt.split('pipeline                                      count')[-1].splitlines():
        m=re.match(r'^(\w+)\s+(?:~\s+)?(\d+)\s+([\d.]+)\s+([\d.]+)',l)
        if m:times[m[1]]=[int(m[2]),float(m[4])]
    stat=dict(model=model,tag=tag,variant=v,mode=mode,position=index,sha=sha,rows=rows,tokens=float(re.search(r'([\d.]+) tokens per cycle',txt)[1]),
        med=statistics.median(vals[8:]),p90=sorted(vals[8:])[79],mean=statistics.mean(vals[8:]),gpu=vals,thermal=[start,end],pipelines=times,cmd=cmd)
    (runs/(tag+'.json')).write_text(json.dumps(stat,indent=2))
    log(tag,sha,round(stat['med'],3),stat['tokens'],start,end,[x for x in times if 'gate_up' in x or 'gather_rows' in x])
if __name__=='__main__':
    for case in sys.argv[1:]:
        model,mode,*run=case.split('-')
        order=['base','candidate','candidate','base']
        offset=0
        if run:
            offset=int(run[0])*4
            if int(run[0])%2: order=['candidate','base','base','candidate']
        for i,v in enumerate(order,1):bench(model,mode,v,offset+i)
