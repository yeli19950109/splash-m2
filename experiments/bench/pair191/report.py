from pathlib import Path
import sys,csv,statistics as st,collections,json,hashlib,zipfile,shutil
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d/'base'))
from dev.benchmarks.abba import compare
labels={'runs':('base','candidate'),'integration':('old','trial'),'narrowed':('base','narrow'),'priced':('base','candidate')}
modes={'plain':'单行','two':'两行复制','draft':'固定 8 行','auto':'自动调度'}
models={'SC117':'SC117','Open':'OpenUncensored'}
def read():
 rows=[]
 for group,(a,b) in labels.items():
  for f in sorted((d/group).glob('*.json')):
   r=json.loads(f.read_text())
   pipelines=r.pop('pipelines')
   r.pop('gpu');r.pop('cmd')
   r.update(group=group,side='A' if r['variant']==a else 'B',batch=(r['position']-1)//4)
   assert r['variant'] in (a,b)
   for key,needle in [('pair','_paired_gate_up'),('general','_columns_gate_up'),('normal','_m8_gate_up'),('gather','moe_gather_rows'),('gate','_gate_up')]:
    hits=[x for name,x in pipelines.items() if needle in name]
    r[key]=sum(x[0] for x in hits);r[key+'_ms']=sum(x[1] for x in hits)
   raw=f.with_suffix('.log').read_text()
   import re
   r['wall_ms_per_token']=float(re.search(r'([\d.]+) wall ms per token',raw)[1])
   r['auto_hist']=str(dict(collections.Counter(map(int,re.findall(r'decode cycle step: (\d+) rows',raw)))))
   r['rows']='/'.join(sorted(set(r['rows'])))
   r['thermal']='/'.join(r['thermal'])
   rows.append(r)
 return rows
data=read()
def sets():
 for group in labels:
  for model in models:
   for mode in modes:
    for i in sorted({r['batch'] for r in data}):
     rs=[r for r in data if (r['group'],r['model'],r['mode'],r['batch'])==(group,model,mode,i)]
     if len(rs)!=4:continue
     if rs[0]['side']=='B':rs=[rs[j] for j in [1,0,3,2]]
     assert ''.join(r['side'] for r in rs)=='ABBA'
     stats=compare(*[r['med'] for r in rs])
     yield (group,model,mode,i),stats,rs
if __name__=='__main__':
 for (group,model,mode,i),x,rs in sets():
  print(group,model,mode,i,'%.3f -> %.3f %+.2f%% spread %.2f%%'%(x['baseline'],x['candidate'],x['regression']*100,x['noise']*100),x['verdict'],'hashes',len({r['sha'] for r in rs}),'dedicated',[r['pair'] for r in rs],'gather',[r['gather'] for r in rs])
 print(len(data),collections.Counter(r['thermal'] for r in data))
