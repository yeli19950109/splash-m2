from summary import *
def verify():
  for key,rs in by_group.items():
    model,mode,num=key
    assert len(rs)==4,key
    assert all(r['thermal']=='nominal/nominal' for r in rs), key
    if mode=='auto':continue
    assert len({(r['sha'],r['tokens']) for r in rs})==1,key
    for r in rs:
      assert r['rows']=={'plain':'1','two':'2','draft':'8'}[mode],(key,r['rows'])
      n=(24 if model=='SC117' else 40) if mode=='plain' and r['variant']=='candidate' else 0
      assert r['dedicated']==n and r['generic']==0 and r['upstream']==40-n and r['gather']==40-n,(key,r)
    print(key,rs[0]['sha'],'matched')
  for p in ['gguf-moe','gguf-moe-sigmoid','gguf-moe-biased']:
    txt=(d/(p+'.log')).read_text()
    assert 'gguf_moe_test: PASS' in txt and 'split and two-row fallbacks checked' in txt
  assert 'match the golden' in (d/'plans.log').read_text()
  assert '4694 kernels' in (d/'kernel-memory.log').read_text()
if __name__=='__main__':verify()
