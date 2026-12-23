from pathlib import Path
from statistics import mean
import re
p=Path(__file__).parent
logs=p/'runs'
for mode in ['chat','counting','two','draft']:
    ids=[(logs/f'{name}-{mode}.ids').read_text().splitlines() for name in ['base','fixed']]
    assert ids[0]==ids[1] and len(ids[0])>=16,mode
    if mode=='chat': assert ids[1][6]=='10776'
    print(mode,len(ids[0]),'matched, token 7', ids[1][6])
data={}
for name in ['base','fixed']:
    cycles=[]
    hc=[]
    for i in [1,2]:
        log=(logs/f'{name}-{i}.log').read_text()
        assert '757939e8e98e3185' in log
        cycles.append(float(re.search('median fused gpu ([0-9.]+) ms',log)[1]))
        kernel='gguf_column_l' if name=='base' else 'gguf_column_l_ordered'
        hc.append(float(re.search(kernel+r'\s+81\s+[\d.]+\s+([\d.]+)',log)[1]))
    print(name,cycles,mean(cycles),1000/mean(cycles),hc,mean(hc))
    data[name]=mean(cycles)
print('gain',100*(data['base']/data['fixed']-1))
