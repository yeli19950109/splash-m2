from report import *
def validate():
 for (g,model,mode,idx),s,rs in sets():
  if mode=='auto':
   for r in rs:
    txt=(d/g/(r['tag']+'.log')).read_text()
    assert 'B1 step class 1-1 rows' in txt if (g=='priced' or (g=='integration' and r['side']=='B') or (g=='runs' and r['side']=='A')) else True,(g,r['tag'])
   continue
  assert len({(r['sha'],r['tokens']) for r in rs})==1,(g,model,mode,[(r['sha'],r['tokens']) for r in rs])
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
  print(g,model,mode,idx,rs[0]['sha'],'OK')
 print(len(data),'runs',collections.Counter(r['thermal'] for r in data))
if __name__=='__main__':validate()
