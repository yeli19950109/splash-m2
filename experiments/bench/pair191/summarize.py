from report import *
def rows(group,model,mode):
 return [r for r in data if r['group']==group and r['model']==model and r['mode']==mode]
def means(rs,key):
 a,b=[st.mean(r[key] for r in rs if r['side']==side) for side in 'AB']
 return a,b,100*(b/a-1)
def tabulate():
 for g in ('integration','priced','narrowed','runs'):
  for model in models:
   for m in modes:
    rs=rows(g,model,m)
    if len(rs)<4:continue
    a,b,dt=means(rs,'med')
    ew=means(rs,'wall_ms_per_token')
    print(f"{g:12} {model:6} {m:6} n={len(rs):2d} med {a:.3f} {b:.3f} {dt:+.2f}% wall {ew[0]:.2f} {ew[1]:.2f} {ew[2]:+.1f}% hash {len(set(r['sha'] for r in rs))}")
if __name__=='__main__':tabulate()
