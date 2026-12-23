import csv
from pathlib import Path
from statistics import median
root=Path(__file__).resolve().parent/'results'
items=[]
fields='variant input prefill_ms prefill_gpu_ms prefill_calls cycles emitted decode_ms decode_gpu_ms decode_calls token_digest thermal'.split()
for l in (root/'real.log').read_text().splitlines():
    if not l.startswith('RUN,'):continue
    r=dict(zip(fields,l.split(',')[1:],strict=True))
    r['warmup']=int(len(items)<2)
    r['pair']=len(items)//2
    items.append(r)
assert ''.join(r['variant'] for r in items)=='ABABBABAABBAAB',len(items)
assert len({(r['emitted'],r['token_digest']) for r in items})==1
assert all(int(r['prefill_calls'])>0 and int(r['decode_calls'])>0 for r in items)
with (root/'model.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=[*fields,'warmup','pair'],lineterminator='\n')
    w.writeheader()
    w.writerows(items)
for phase,counts in [('prefill','input'),('decode','emitted')]:
    def values(v,k):return [float(r[k]) for r in items[2:] if r['variant']==v]
    for suffix in ['_ms','_gpu_ms']:
        a,b=[values(v,phase+suffix) for v in 'AB']
        tokens=sum(values('A',counts))
        paired=[100*(x/y-1) for x,y in zip(a,b)]
        print(phase+suffix,'A/B tok/s',round(tokens*1000/sum(a),3),round(tokens*1000/sum(b),3),'change %.3f%%'%(100*(sum(a)/sum(b)-1)), 'median %.3f%%'%median(paired),'wins',sum(v>0 for v in paired), 'changes', [round(v,2) for v in paired])
