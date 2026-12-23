from pathlib import Path
import re, statistics as st, csv, math
root=Path(__file__).resolve().parent
data={}
for path in sorted((root/'runs').glob('*-[0-9]*-?.log')):
    n,block,v=path.stem.split('-')
    s=path.read_text()
    def take(p): return re.search(p,s,re.M)[1]
    def pipe(name):
        a=re.search('^'+name+r'\s+(?:~\s+)?(\d+)\s+[\d.]+\s+([\d.]+)',s,re.M)
        return (int(a[1]),float(a[2])) if a else (0,0.)
    count,gather=pipe('moe_gather_rows')
    gate=pipe('moe_expert_gguf_mma_m8_gate_up')
    down=pipe('moe_expert_gguf_mma_m8_down')
    assert int(take(r'40 visits of (\d+) rows'))==int(n) and gate[0]==down[0]==40
    assert count==(40 if v=='A' or v=='B' and int(n)>8 else 0)
    times=list(map(float,take('fused gpu ms in order: (.*)').split()))
    assert len(times)==48
    r=dict(rows=n,block=block,variant=v,digest=take('digest (\\w+)'),tok=float(take('([\\d.]+) tokens per cycle')),gpu=float(take('median fused gpu ([\\d.]+)')),steady=round(st.median(times[2:]),4),wall=float(take('([\\d.]+) wall ms per token')),captured=float(take('([\\d.]+) ms as a captured cycle')),dispatch=int(take('cycles of (\\d+) dispatches')),gathers=count,gather=gather,gate=gate[1],down=down[1])
    data.setdefault(n,{}).setdefault(v,{})[block]=r
with (root/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(r))
    w.writeheader()
    for n,by in data.items():
        print('rows',n)
        for v,blocks in sorted(by.items()):
            w.writerows(blocks.values())
            print(v, [b['gpu'] for b in blocks.values()],{k:round(st.mean(b[k] for b in blocks.values()),4) for k in list(r)[5:]})
        print({(b['digest'], b['tok']) for g in by.values() for b in g.values()})
        for v in ['A','B']:
            if v not in by or 'C' not in by: continue
            pairs=[(a,by['C'][i]) for i,a in by[v].items() if i in by['C']]
            if not pairs: continue
            for key in ['gpu','steady','captured','gate','wall']:
                a=st.mean(x[key] for x,y in pairs)
                deltas=[y[key]-x[key] for x,y in pairs]
                d=st.mean(deltas)
                print(v,'-> C',key,round(d,4),round(d/a*100,3),'%',sum(x<0 for x in deltas),'wins /',len(pairs),[round(x,3) for x in deltas])
                if len(pairs)==6:
                    h=2.571*st.stdev(deltas)/math.sqrt(6)
                    print('paired t 95% CI',round(d-h,4),round(d+h,4))

