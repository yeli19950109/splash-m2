import sys,json,re,csv,statistics as st
from pathlib import Path
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d/'base'))
from dev.benchmarks.abba import compare
data=[]
by_group={}
for f in sorted((d/'runs').glob('*.json')):
 r=json.loads(f.read_text())
 m=r['mode']
 v=r['variant']
 times=r.pop('pipelines')
 r.pop('gpu');r.pop('cmd')
 raw=f.with_suffix('.log').read_text()
 r['wall_per_token_ms']=float(re.search(r'([\d.]+) wall ms per token',raw)[1])
 r['rows']='/'.join(sorted(set(r['rows'])))
 r['thermal']='/'.join(r['thermal'])
 r['autoSteps']=','.join(re.findall(r'decode cycle step: (\d+) rows',raw))
 for label,pattern in [('gather','^moe_gather_rows$'),('dedicated','_paired_gate_up'),('generic','_columns_gate_up'),('upstream','_m8_gate_up'),('gate','_gate_up')]:
  a=[x for name,x in times.items() if re.search(pattern,name)]
  r[label]=sum(x[0] for x in a)
  r[label+'_ms']=sum(x[1] for x in a)
 r['batch']=(r['position']-1)//4
 data.append(r)
 by_group.setdefault((r['model'],m,r['batch']),[]).append(r)
def comparison(rs):
 assert len(rs)==4
 if rs[0]['variant']=='candidate':rs=[rs[i] for i in [1,0,3,2]]
 assert [r['variant'] for r in rs]==['base','candidate','candidate','base']
 return compare(*[r['med'] for r in rs])
def summarize():
 for k,rs in by_group.items():
  line=' '.join(f"{r['med']:.3f}" for r in rs)
  print(k,line,[(r['dedicated'],r['generic'],r['gather']) for r in rs],len(set(r['sha'] for r in rs)),'digests')
  if len(rs)==4:
   a=comparison(rs)
   print(f"{a['baseline']:.3f} → {a['candidate']:.3f}, {a['regression']:+.2%}, noise {a['noise']:.2%}, {a['verdict']}")
 if data:
  with (d/'samples.csv').open('w') as out:
   w=csv.DictWriter(out,list(data[0]));w.writeheader();w.writerows(data)
if __name__=='__main__':summarize()
