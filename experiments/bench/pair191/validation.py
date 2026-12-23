from report import *
def verify():
 assert len(list(sets()))*4==len(data)
 for (group,model,mode,i),stats,rs in sets():
  if mode=='auto':
   print(group,model,'auto',len(set(r['sha'] for r in rs)),[(r['auto_hist'],r['tokens'],r['wall_ms_per_token']) for r in rs])
   continue
  assert len({(r['sha'],r['tokens']) for r in rs})==1,(group,model,mode)
  for r in rs:
   assert r['rows']=={'plain':'1','two':'2','draft':'8'}[mode]
   v=r['variant']
   if v=='old':
    pair=40 if model=='Open' and mode=='plain' else 0
    gather=0
   else:
    pair=0 if mode!='plain' or v=='base' or (v=='narrow' and model=='Open') else (24 if model=='SC117' else 40)
    gather=40-pair
   assert (r['pair'],r['general'],r['normal'],r['gather'])==(pair,0,40-pair,gather),(r['tag'],r['pair'],r['general'],r['normal'],r['gather'])
  print(group,model,mode,i,rs[0]['sha'],'OK')
 for p in ['gguf-moe','gguf-moe-sigmoid','gguf-moe-biased']:
  txt=(d/(p+'.log')).read_text()
  assert 'gguf_moe_test: PASS' in txt and 'split and two-row fallbacks checked' in txt
 assert 'match the golden' in (d/'plans.log').read_text()
 assert '4694 kernels' in (d/'kernel-memory.log').read_text()
 print(len(data),'samples',collections.Counter(r['thermal'] for r in data))
if __name__=='__main__':verify()
