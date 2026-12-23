from pathlib import Path
import shutil,os,subprocess
d=Path.cwd()
def copy(old,new,paths):
 for f in paths:shutil.copyfile(old/f,new/f)
def clonebuild(old,new):
 if not (new/'build').exists():subprocess.run(['cp','-cRp',old/'build',new/'build'],check=True)
 for root in ['runtime','dev','Makefile']:
  for f in ((new/root).rglob('*') if root!='Makefile' else [new/root]):
   g=old/f.relative_to(new)
   if f.is_file() and g.is_file() and f.read_bytes()==g.read_bytes():os.utime(f,ns=(g.stat().st_atime_ns,g.stat().st_mtime_ns))
p=d/'narrow/runtime/ops/MoE.cpp'
s=p.read_text()
i=s.index('  const auto supported =')
s=s[:i]+'''  return weights.gate.routed.formatId == GGUF_FMT_Q4K && weights.up.routed.formatId == GGUF_FMT_Q4K &&
         weights.gate.shared.formatId == GGUF_FMT_Q80 && weights.up.shared.formatId == GGUF_FMT_Q80;
'''+s[s.index('\n}',i):].replace('\n}', '}',1)
p.write_text(s)
p=d/'narrow/dev/tests/engine/gguf_moe_test.mm'
s=p.read_text().replace('    for (const auto [routed, shared] : {std::pair{Q4K, Q4K}, {Q6K, Q4K}, {IQ4XS, IQ4XS}, {Q4K, IQ4XS}}) {','    {').replace('{routed, routed, Q40, shared, shared, Q40}', '{Q4K, Q4K, Q40, Q80, Q80, Q40}')
p.write_text(s)
clonebuild(d.parent/'picks-191/single',d/'narrow')
changed=subprocess.check_output(['git','-C','candidate','diff','--name-only','8f16763d','HEAD'],text=True).splitlines()
copy(d/'candidate',d/'trial',changed+['runtime/metal/abi/MoE.h','runtime/metal/kernels/common/gguf_column_tile.h','dev/tests/engine/kernel_selection_golden.txt','dev/tests/engine/execution_plans_test.cc'])
clonebuild(d/'candidate',d/'trial')
