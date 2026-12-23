import bench,sys
from pathlib import Path
d=bench.d
sets={'narrowed':('base','narrow'),'priced':('base','candidate'),'integration':('old','trial')}
series=sys.argv[1]
if series=='integration' and 'pairColumnLanes' in (d/'trial/runtime/ops/MoE.hpp').read_text():
    sys.exit('Defer m2max comparison until the general lane pairing path is removed.')
bench.runs=d/series
bench.runs.mkdir(exist_ok=True)
for case in sys.argv[2:]:
 model,mode,*run=case.split('-')
 n=int(run[0]) if run else 0
 a,b=sets[series]
 for i,v in enumerate(([b,a,a,b] if n%2 else [a,b,b,a]),1):bench.bench(model,mode,v,i+n*4)
