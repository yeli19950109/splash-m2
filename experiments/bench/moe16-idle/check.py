from pathlib import Path
import re,statistics as st,math,csv
root=Path(__file__).resolve().parent
data={}
for log in sorted((root/'runs').glob('16-[0-9]*-?.log')):
    s=log.read_text()
    if 'fused census:' not in s: continue
    n,i,v=log.stem.split('-')
    def find(p): return re.search(p,s,re.M)[1]
    def pipe(name):
        m=re.search('^'+name+r'\s+(?:~\s+)?(\d+)\s+[\d.]+\s+([\d.]+)',s,re.M)
        return (int(m[1]),float(m[2])) if m else (0,0.)
    count,gather=pipe('moe_gather_rows')
    gate=pipe('moe_expert_gguf_mma_m8_gate_up')
    down=pipe('moe_expert_gguf_mma_m8_down')
    assert int(find(r'40 visits of (\d+) rows'))==16 and gate[0]==down[0]==40
    assert count==(40 if v in 'ABD' else 0)
    times=list(map(float,find('fused gpu ms in order: (.*)').split()))
    assert len(times)==48
    r=dict(variant=v,block=int(i),gpu=float(find(r'median fused gpu ([\d.]+)')),steady=round(st.median(times[2:]),4),tail=st.median(times[-16:]),wall=float(find(r'([\d.]+) wall ms per token')),prefill=float(find(r'prefill 2048 rows: ([\d.]+)')),digest=find(r'digest (\w+)'),tok=float(find(r'([\d.]+) tokens per cycle')),dispatch=int(find(r'cycles of (\d+) dispatches')),gathers=count,gather=gather,gate=gate[1],down=down[1],first=times[0],second=times[1],early60=sum(x>60 for x in times[:2]),later60=sum(x>60 for x in times[2:]),maxafter=max(times[2:]),routing=find(r'^routed experts (.*)'))
    data.setdefault(v,{})[int(i)]=r
if not data: quit()
with (root/'summary.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(r))
    writer.writeheader()
    for v,rs in sorted(data.items()):
        writer.writerows(rs.values())
        print(v,'gpu',[b['gpu'] for b in rs.values()],'mean/median',round(st.mean(b['gpu'] for b in rs.values()),3),round(st.median(b['gpu'] for b in rs.values()),3),'over60 first two / rest',sum(b['early60'] for b in rs.values()),sum(b['later60'] for b in rs.values()),'maxafter',max(b['maxafter'] for b in rs.values()))
print('digests',set((r['digest'],r['tok']) for g in data.values() for r in g.values()),'route patterns',len(set(r['routing'] for g in data.values() for r in g.values())))
def values(v,k): return [r[k] for r in data[v].values()]
def paired(a,b,k):
    ds=[data[b][i][k]-data[a][i][k] for i in data[a] if i in data[b]]
    d=st.mean(ds)
    h=2.571*st.stdev(ds)/math.sqrt(6) if len(ds)==6 else float('nan')
    return d,d*100/st.mean(values(a,k)),sum(x<0 for x in ds),d-h,d+h
for a,b in ['BC','AC','DE']:
    if a not in data or b not in data: continue
    for k in ['gpu','steady','tail','wall','gate','down','gather']:
        print(a,b,k,'delta, %, wins, CI',*[round(x,4) for x in paired(a,b,k)])
