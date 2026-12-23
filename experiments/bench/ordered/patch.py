from pathlib import Path
from subprocess import run,check_output
d=Path('build/ordered')
paths=['runtime/ops/LinearGguf.cpp','runtime/metal/kernels/decode/linear_gguf_ordered.metal','dev/tests/engine/gguf_projection_test.mm']
patch=''
for f in paths:
 a='base/'+f if (d/'base'/f).exists() else '/dev/null'
 r=run(['git','diff','--no-index','--',a,'k4/'+f],cwd=d,stdout=-1)
 assert r.returncode==1
 patch+=r.stdout.decode().replace('a/base/','a/').replace('a/k4/','a/').replace('b/k4/','b/')
(d/'ordered-vs-26030393.patch').write_text(patch)
undo=check_output(['git','diff','efeab6e1','26030393','--','runtime/ops/KernelCalibration.hpp','dev/tests/engine/linear_plan_test.mm','dev/tests/engine/kernel_selection_golden.txt']).decode()
(d/'ordered-vs-166.patch').write_text(undo+patch)
