from pathlib import Path
import csv,json,statistics,collections,sys
base=Path(__file__).resolve().parent
groups=['m1','up','m2']
labels=['1-m1','2-up','3-m2','4-m2','5-up','6-m1']
sizes=[512,4096,16384]
tasks=['series','code']
keys=['wall','ttft','prefill_tps','decode_tps','step_ms','acceptance','steps','decode_time']
samples=[]
def agg(rows):
    def total(field):return sum(r[field] for r in rows)
    n=len(rows)
    dec=total('wall')-total('ttft')
    return dict(wall=total('wall')/n,ttft=total('ttft')/n,prefill_tps=1000*total('prefill_tokens')/total('prefill_ms'),decode_tps=1000*(total('output')-n)/dec,step_ms=total('decode_gpu')/total('steps'),acceptance=100*total('accepted')/total('drafted'),steps=total('steps')/n,decode_time=dec/n)
def select(v=None,size=None,task=None,lab=None,items=None):
    return [r for r in samples if (not v or r['label'].endswith('-'+v)) and (not size or r['size']==size) and (not task or r['task']==task) and (not lab or r['label']==lab) and (items is None or (r['size'],r['task']) in items)]
def compare(a,b):
    return {k:(b[k]/a[k]-1)*100 for k in keys}
for label in labels:
    f=base/(label+'.jsonl')
    if not f.exists(): continue
    for line in f.read_text().splitlines():
        r=json.loads(line)
        if r['task']=='warm':continue
        raw=json.loads((base/f"{label}-{r['size']}-{r['task']}.json").read_text())
        m=raw['metrics']
        assert m['speculation']['cycles']==r['steps'] and m['speculation']['drafted_tokens']==r['drafted'] and m['speculation']['accepted_draft_tokens']==r['accepted']
        assert m['cache']['matched_tokens']==r['cached']==0 and r['output']==256 and m['decode']['tokens']==255
        assert r['prompt']==r['prefill_tokens']==m['prefill']['tokens']
        assert raw['usage']['completion_tokens_details']['reasoning_tokens']==0
        assert abs(m['request_latency']['wall_ms']-r['wall'])<100
        r['server_ms']=m['request_latency']['wall_ms']
        r['version']=label.split('-')[1]
        r['acceptance']=r['accepted']/r['drafted']
        samples.append(r)
def fmt(m):
    return ' '.join(f'{k}:{m[k]:.2f}' for k in keys)
if __name__=='__main__':
    for lab in labels:
        rows=select(lab=lab)
        if rows:print(lab,len(rows),fmt(agg(rows)),sum(r['wall'] for r in rows)/1000)
    print(collections.Counter((r['thermal'],r['pressure']) for r in samples))
    if '--final' in sys.argv:
        assert len(samples)==36
        for s in sizes:
            for t in tasks:
                rows=select(size=s,task=t)
                assert [r['label'] for r in rows]==labels and len(set(r['prompt_hash'] for r in rows))==len(set(r['prompt'] for r in rows))==1
                print(s,t,rows[0]['prompt'],' '.join(r['sha'][:6]+'-'+str(r['steps']) for r in rows))
        for s,t in [(None,None)]+[(s,None) for s in sizes]+[(None,t) for t in tasks]+[(s,t) for s in sizes for t in tasks]:
            print('----',s,t)
            data={v:agg(select(v,s,t)) for v in groups}
            for v in groups:print(v,fmt(data[v]))
            for v in groups[:2]:print('vs '+v,fmt(compare(data[v],data['m2'])))
        with (base/'samples.csv').open('w') as f:
            w=csv.DictWriter(f,list(samples[0]))
            w.writeheader()
            w.writerows(samples)
