from analyze import *
from bench import orders
assert len(records)==36
for m in modes:
 a=[r for r in records if r['mode']==m]
 variants=orders[m].split()
 assert [r['variant'] for r in a] == variants+variants[::-1]
 print(m,len(a),collections.Counter(r['sha'] for r in a),collections.Counter(r['rows'] for r in a))
 for r in a:
  assert r['rows']==dict(plain='1',draft='8',two='2')[m]
  assert r['paired_n']==0
  assert r['moe_n']==40 and r['gather_n']==(40 if r['variant'] in ['base','single','col'] else 0)
  assert r['mix_n']==(0 if m=='draft' else 81)
  assert r['thermal']=='nominal/nominal'
 assert len(set(r['sha'] for r in a))==1
 assert len(set(r['tokens'] for r in a))==1
for v in exp:
 assert 'PASS execution plans' in (d/(v+'.plans.log')).read_text()
for v in ['base','single']:
 assert 'match the golden' in (d/(v+'.plans.log')).read_text()
assert 'gguf_moe_test: PASS' in (d/'single.test.log').read_text()
assert 'gguf-projection: PASS' in (d/'col.test.log').read_text()
extra=[json.loads(x.read_text()) for x in sorted((d/'repeat').glob('*.json'))]
assert [r['variant'] for r in extra]==['base','all','all','base']
assert all(r['sha']==stat('plain','base')[0]['sha'] for r in extra)
print('repeat',[(r['variant'],r['med'],r['thermal']) for r in extra])
print('OK')
second=[json.loads(x.read_text()) for x in sorted((d/'twocol').glob('*.json'))]
assert [r['variant'] for r in second]==['base','col','col','base']
assert all(r['sha']==stat('two','base')[0]['sha'] for r in second)
assert all(r['thermal']==['nominal','nominal'] for r in second+extra)
print('twocol',[(r['variant'],r['med'],r['thermal']) for r in second])
