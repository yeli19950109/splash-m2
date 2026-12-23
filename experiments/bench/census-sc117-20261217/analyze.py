from pathlib import Path
from statistics import mean,median
import csv,re,sys,hashlib,math,collections,json
d=Path(__file__).resolve().parent
runs=[]; pipes=[]; routing=[]; cycles=[]; byrun={}
def write(name,rows):
    if not rows: return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (d/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for r in rows: w.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in r.items()})
for f in sorted(d.glob('*-?-?.log')):
    s=f.read_text()
    if 'fused census:' not in s or 'table per_layer_token_embd.weight reads:' not in s:continue
    mode,i,m=f.stem.split('-'); id=dict(mode=mode,run=int(i),model=m)
    def get(p): return re.search(p,s,re.M).groups()
    nt,pre=get(r'^== prefill (\d+) rows: ([\d.]+) ms fused')
    digest,=get('output digest (\\w+)')
    med,wall,tc,wt=get(r'median fused gpu ([\d.]+) ms, wall ([\d.]+) ms, \d+ command\(s\) per cycle, ([\d.]+) tokens per cycle, ([\d.]+) wall ms per token')
    gm=float(get('mean fused gpu ([\\d.]+) ms')[0])
    times=list(map(float,get(r'fused gpu ms in order: (.*)')[0].split()))
    starts=len(re.findall('answer cycle: lane 0, cycle 1,',s))
    n=len(times); tokens=round(n*float(tc))
    assert abs(tokens/n-float(tc))<.00501 and n in (48,64)
    cap,disp,whole,replay=get(r'fused census: (\d+) cycles of (\d+) dispatches; the cycle [\d.]+ ms fused, ([\d.]+) ms as a captured cycle .*?, ([\d.]+) ms as each pipeline alone')
    rows=re.findall(r'(\d+) visits of (\d+) rows, (\d+) a row: ([\d.]+) \(([\d./]+)\)',s)
    assert len(rows)==8 and int(cap)==8
    for cid,(vis,a,b,c,hist) in enumerate(rows,1):
        routing.append(dict(**id,census_cycle=cid,layers=int(vis),verified_rows=int(a),topk=int(b),distinct_per_layer=float(c),**dict(zip(['routes1','routes2to4','routes5to8','routes9to16','routes17plus'],map(float,hist.split('/'))))))
    table=s.split('replayed_us   ratio\n')[1].split('table per_layer_token_embd.weight')[0].strip().splitlines()
    for line in table:
        p=line.split()
        if len(p) not in [6,7]:raise ValueError(line)
        count,us,ms,lo,hi=p[-5:]
        assert abs(float(us)*int(count)/1000-float(ms))<0.00051+int(count)*.0000051,(f,line)
        pipes.append(dict(**id,kernel=p[0],indirect=int('~' in p),count=int(count),fused_us=float(us),fused_ms=float(ms),least_ms=float(lo),most_ms=float(hi)))
    byrun[f.stem]={p['kernel']:p for p in pipes if all(p[k]==v for k,v in id.items())}
    steps=re.findall(r'step: (\d+) rows at lane cap (\d+) .*?verified (\d+), retained (\d+), wall ([\d.]+) ms, gpu ([\d.]+) ms',s)
    r=dict(**id,input_tokens=int(nt),prefill_ms=float(pre),prefill_tps=int(nt)*1000/float(pre),cycles=n,output_tokens=tokens,tokens_per_cycle=tokens/n,median_gpu_ms=float(med),mean_gpu_ms=gm,mean_wall_ms=float(wt)*tokens/n,wall_ms_per_token=float(wt),wall_tps=1000/float(wt),gpu_tps=1000*tokens/n/gm,digest=digest,starts=starts,census_rows=mean(int(x[1]) for x in rows),distinct_experts=mean(float(x[3]) for x in rows),census_dispatches_last=int(disp),captured_ms=float(whole),isolated_sum_ms=float(replay),listed_kernels=len(table))
    assert len(steps) in [0,n]
    for j,t in enumerate(times):
        entry=dict(**id,cycle=j+1,fused_gpu_ms=t)
        if steps:
            req,lc,ver,ret,tw,tg=steps[j]
            entry.update(planned_rows=int(req),cap=int(lc),verified=int(ver),retained=int(ret),runtime_wall_ms=float(tw))
        cycles.append(entry)
    if steps:
        r.update(verified_rows_mean=mean(int(x[2]) for x in steps),retained_sum=sum(int(x[3]) for x in steps))
        first=0
        for j,x in enumerate(steps,1):
            first+=int(x[3])
            if first>=127:
                r.update(first_answer_cycles=j,first_retained=first,first_gpu_ms=sum(times[:j]),first_inner_wall_ms=sum(float(y[4]) for y in steps[:j]))
                break
    if 'first_answer_cycles' in r and starts>=2 and r['first_retained'] in (127,128):
        j=r['first_answer_cycles']
        assert r['output_tokens']-r['retained_sum']==128-first
        first_emitted=int(steps[0][3])
        r.update(first_output_tokens=128,first_tpc=128/j,first_gpu_tps=128000/r['first_gpu_ms'],first_inner_tps=128000/r['first_inner_wall_ms'],after_first_internal_tps=(128-first_emitted)*1000/(r['first_inner_wall_ms']-float(steps[0][4])),first_rows=mean(int(x[2]) for x in steps[:j]))
    runs.append(r)
write('runs',runs);write('census',pipes);write('routing',routing);write('cycles',cycles)
def subset(mode,m):return [r for r in runs if r['mode']==mode and r['model']==m]
def agg(mode,m):
    a=subset(mode,m)
    out={k:mean(r[k] for r in a) for k in a[0] if isinstance(a[0][k],(int,float)) and all(k in r for r in a)}
    out['prefill_tps']=1000*out['input_tokens']/out['prefill_ms']
    out['wall_tps']=1000*out['tokens_per_cycle']/out['mean_wall_ms']
    out['gpu_tps']=1000*out['tokens_per_cycle']/out['mean_gpu_ms']
    return out
def kv(mode,m,pat):
    a=[]
    for r in subset(mode,m):
        rows=byrun[mode+'-'+str(r['run'])+'-'+m]
        a.append(sum(p['fused_ms'] for k,p in rows.items() if re.fullmatch(pat,k)))
    return mean(a)
if __name__=='__main__':
    for mode in ['plain','draft','long']:
        for m in 'OS':
            if not subset(mode,m):continue
            a=agg(mode,m)
            print(mode,m,{k:round(v,3) for k,v in a.items() if k not in ['run','input_tokens','wall_ms_per_token','census_dispatches_last','captured_ms','isolated_sum_ms']})
            print('gate/down/sparse/gdn:',*[round(kv(mode,m,p),4) for p in [r'moe_expert_.*gate_up',r'moe_expert_.*down',r'attention_q8_sparse_sgf.*',r'verify_gdn.*']])
