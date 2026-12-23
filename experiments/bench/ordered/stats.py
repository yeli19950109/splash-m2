from pathlib import Path
import statistics as st,re
v={}
for key in ('base','split','k4'):
 rows=[]
 for i in range(1,5):
  data=Path(f'runs/plain-{key}-{i}.log').read_text()
  def find(s):return re.search(s,data)[1]
  row=float(find(r'median fused gpu ([\d.]+)')),float(find(r'gguf_column_l\S*\s+81\s+[\d.]+\s+([\d.]+)')),float(find(r', ([\d.]+) ms as a captured cycle')),find(r'output digest (\w+)')
  print(key,i,*row)
  rows.append(row)
 ms,low,cap,digest=zip(*rows)
 assert len(set(digest))==1
 v[key]=(st.mean(ms),st.mean(low),st.mean(cap),1000/st.mean(ms))
 print(key, v[key],100*(v[key][3]/v['base'][3]-1))
print("retained",(v['k4'][3]-v['base'][3])/(v['split'][3]-v['base'][3]))
