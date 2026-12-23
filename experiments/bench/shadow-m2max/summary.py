import json,statistics
from pathlib import Path
d=Path(__file__).parent
rows=[json.loads(l) for l in (d/'results.jsonl').read_text().splitlines()]
assert not any(r['cache_n'] for r in rows)
for mode in ['auto','all']:
 for task in ['json','short','diff','prose']:
  times=[]
  for arm in 'AB':
   rr=[r for r in rows if r['arm']==arm and r['mode']==mode and r['task']==task]
   if not rr: continue
   t=statistics.mean(r['wall'] for r in rr)
   times.append(t)
   print(mode,task,arm,len(rr),round(statistics.mean(r['predicted_per_second'] for r in rr),1), round(t,3),[r['predicted_n'] for r in rr],[r['sha'] for r in rr],[r.get('correct') for r in rr])
  if len(times)==2: print('wall delta %.1f%%'%((times[1]/times[0]-1)*100))
