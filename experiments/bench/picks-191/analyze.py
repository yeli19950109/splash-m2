import csv,json,re,sys,statistics as st,collections
from pathlib import Path
d=Path(__file__).resolve().parent
exp=['base','single','inplace','lane','moe','col','all']
modes=['plain','two','draft']
mnames={'plain':'单行解码','two':'双行复制','draft':'DFlash2 固定 8 行'}
titles=['上游','专用单行','原地读取','原地 + 分块配对','完整 MoE','列投影','MoE + 列投影']
t=dict(zip(exp,titles))
sha={v:'8f16763d' if v=='base' else (d/(v+'.commit')).read_text()[:8] for v in exp}
files=sorted((d/'runs').glob('*.json'))
records=[]
for f in files:
 r=json.loads(f.read_text())
 pipes=r.pop('pipelines'); r.pop('cmd'); durations=r.pop('gpu')
 r['rows']='/'.join(sorted(set(r['rows'])))
 r['thermal']='/'.join(r['thermal'])
 r['commit']=sha[r['variant']]
 for field,pattern in [('moe','^moe_expert_gguf_mma_m8_.*gate_up'),('gather','^moe_gather_rows'),('paired','_paired_gate_up'),('col','^gguf_column_'),('mix','^gguf_column_u$'),('fused','^gguf_column_fused$'),('down','^moe_expert_gguf_mma_m8_down')]:
  matches=[x for p,x in pipes.items() if re.search(pattern,p)]
  r[field]=sum(x[1] for x in matches)
  r[field+'_n']=sum(x[0] for x in matches)
 records.append(r)
def stat(m,v):return [r for r in records if r['mode']==m and r['variant']==v]
def mean(m,v,key='med'):return st.mean(r[key] for r in stat(m,v))
def gain(m,v,b='base',key='med'):return (mean(m,v,key)/mean(m,b,key)-1)*100
def spread(m,v):return 100*(max(r['med'] for r in stat(m,v))-min(r['med'] for r in stat(m,v)))/mean(m,v)
def show():
 for m in modes:
  print(m,'n',sum(1 for r in records if r['mode']==m),collections.Counter(r['sha'] for r in records if r['mode']==m))
  for v in exp:
   a=stat(m,v)
   if a: print(v,[r['med'] for r in a],*[f'{k}={mean(m,v,k):.3f}' for k in ('med','moe','gather','paired','col','mix','fused','down')],f'{gain(m,v):+.2f}% n={len(a)} spread={spread(m,v):.1f}%')
 print(collections.Counter(r['thermal'] for r in records))
def writecsv():
 with (d/'samples.csv').open('w') as out:
  w=csv.DictWriter(out,list(records[0]));w.writeheader();w.writerows(records)
if __name__=='__main__':
 show()
 if records:writecsv()
