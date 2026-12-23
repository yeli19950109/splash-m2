from pathlib import Path
from statistics import mean,median
import re,sys
d=Path(__file__).resolve().parent
def row(f):
 data=f.read_text()
 def val(p):
  m=re.search(p,data)
  return m[1] if m else None
 def col(p):
  return sum(float(x) for x in re.findall('^'+p+r'\S*\s+(?:~\s+)?\d+\s+[\d.]+\s+([\d.]+)',data,re.M))
 return [float(val('median fused gpu ([0-9.]+) ms')),float(val(r', ([\d.]+) ms as a captured cycle')),float(val(r'rows: ([\d.]+) ms')),col('gguf_column_l'),col(r'moe_expert_gguf_mma_m8_\S*gate_up'),col('moe_gather_rows'),col('attention_q8_sparse'),float(val(r'([\d.]+) tokens per cycle')),val(r'output digest (\w+)')]
print('Variant             med_ms  replay  prefill    low    gate   gath sparse    t/c  digest')
for mode in ['plain','draft','rows16','two']:
 for v in ['before','ordered','combined']:
  rows=[]
  for f in sorted((d/'runs').glob(f'{mode}-{v}-*.log')):
   if not 'fused census' in f.read_text():continue
   r=row(f)
   print(f.stem.ljust(21),*[f'{x:6.3f}' for x in r[:-1]],r[-1])
   rows.append(r)
  if rows:
   print('  Mean',mode,v,*[round(mean(x),4) for x in list(zip(*rows))[:-1]],round(1000/mean(r[0] for r in rows),3))
