from results import *
import re
for v in groups:
 labs=[l for l in labels if l.endswith(v)]
 rows=select(v)
 if len(rows)!=12:continue
 wa=[sum(r['wall'] for r in select(lab=l))/1e3 for l in labs]
 print(v,'sums',wa,'spread_pct',abs(wa[0]-wa[1])*100/statistics.mean(wa))
 for lab in labs:
  log=(base/(lab+'.server.log')).read_text()
  assert 'memory holds their 20449 MiB' in log and 'in 199 MiB' in log
  assert ('Neural Engine mixer offload active: gates, fp16, 40 layers' in log)==(v=='m2')
  assert 'Runtime precision on GPU family 8 with 38 cores: weights auto' in log and 'activations bf16' in log and 'context 32K' in log
  assert log.count('Done · request')==7
  for r in select(lab=lab):
   raw=json.loads((base/f"{lab}-{r['size']}-{r['task']}.json").read_text())
   for status in ('before','after'):
    assert raw[status]['thermal_state']=='nominal' and raw[status]['memory_pressure']=='normal'
    assert raw[status]['metrics']['metal_failures']==raw[status]['metrics']['capacity_failures']==0
 for kind in ['series','code']:
  a=select(v,task=kind)
  print(kind,'sha variants',len(set(r['sha'] for r in a)), 'steps',[r['steps'] for r in a],fmt(agg(a)))
if len(samples)==36:
 for v in groups[:2]:
  a=agg(select(v)); m=agg(select('m2'))
  print('vs',v,'e2e savings per set',6*(a['wall']-m['wall'])/1000,'ttft',6*(a['ttft']-m['ttft'])/1000,'decode',6*(a['decode_time']-m['decode_time'])/1000)
  for s in sizes:
   print(s,'per req', (agg(select(v,s))['wall']-agg(select('m2',s))['wall'])/1000,'s')
  print('all-prefill',[(s,t,round(compare(agg(select(v,s,t)),agg(select('m2',s,t)))['prefill_tps'],2))for s in sizes for t in tasks])
