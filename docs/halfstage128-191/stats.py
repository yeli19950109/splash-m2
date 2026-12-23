import csv,json,sys,statistics
from pathlib import Path
folder=Path(__file__).resolve().parent/'results'
rows=[]
def shift(a,b): return 100*(b/a-1)
for fn in sys.argv[1:]:
    data=json.loads((folder/(fn+'.json')).read_text())
    assert data['kv_format']=='int8' and data['device']=='Apple M2 Max'
    cases=data['cases']
    assert len(cases)%2==0
    results=[]
    for i in range(0,len(cases),2):
        a,b=cases[i:i+2]
        assert a['variant']==0 and b['variant']==1
        if fn.endswith('-reverse'):a,b=b,a
        keys=['shape','history','qsa','kind','lanes','rows','located','list_entries','output_digest','splits']
        assert all(a[k]==b[k] for k in keys)
        kernel='attention_q8_sparse_'+('located_' if a['located'] else '')+'sgf_kv2_g8_vt'
        r=dict(test=fn,**{k:a[k] for k in keys},base_ms=a['fused_ms'],trial_ms=b['fused_ms'],kernel_base_ms=a['pipelines'][kernel],kernel_trial_ms=b['pipelines'][kernel])
        r['change_pct']=round(shift(r['base_ms'],r['trial_ms']),4)
        r['kernel_pct']=round(shift(r['kernel_base_ms'],r['kernel_trial_ms']),4)
        results.append(r);rows.append(r)
    for phase in ['prefill','verify']:
        part=[r for r in results if r['kind']==phase]
        if not part:continue
        change=lambda x:shift(sum(r[x+'base_ms'] for r in part),sum(r[x+'trial_ms'] for r in part))
        print(fn,phase,len(part),'sum %.2f%% med %.2f%% kernel %.2f%% faster %d'%(change(''),statistics.median(r['change_pct'] for r in part),change('kernel_'),sum(r['change_pct']<0 for r in part)),'B1R8 or PP',[(r['history'],r['change_pct']) for r in part if r['lanes']==1 and r['rows'] in (8,2048)])
if rows:
    with (folder/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
