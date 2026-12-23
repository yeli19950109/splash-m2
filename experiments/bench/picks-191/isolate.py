from pathlib import Path
import sys,subprocess,re
base='8f16763d'
m2='2df0440d'
def file(f,ref=base):return subprocess.check_output(['git','show',ref+':'+f],text=True)
def save(f,s):
 assert '<<<<<<<' not in s
 Path(f).write_text(s)
def take(s,start,end):return s[s.index(start):s.index(end,s.index(start))]
def swap(s,other,start,end):return s.replace(take(s,start,end),take(other,start,end))
cal='runtime/ops/KernelCalibration.hpp'
kc='runtime/ops/KernelSelection.cpp'
mo='runtime/ops/MoE.cpp'
mh='runtime/ops/MoE.hpp'
mt='runtime/metal/kernels/shared/moe_gguf_mma.metal'
gc='runtime/metal/kernels/common/gguf_column_tile.h'
kt='dev/tests/engine/kernel_selection_test.cc'
gt='dev/tests/engine/gguf_moe_test.mm'
ep='runtime/ops/ExecutionPlans.cpp'
def pair():
 save(ep,file(ep))
 save(kc,file(kc,m2).replace('  config.pairColumnLanes = calibration.moe.pairColumnLanes;\n',''))
 save(mh,file(mh).replace('  bool chainedPasses = false;', '  bool chainedPasses = false;\n  bool pairSingleRow = false;'))
 s=file(mo)
 s=s.replace('// The expert passes over the grouped tiles',take(file(mo,'3f7ae6cc'),'// With a single input row','// The expert passes over the grouped tiles')+'// The expert passes over the grouped tiles')
 s=s.replace('  metal::BufferList gateUpBuffers{','  const bool paired = pairedInput(plan, weights);\n  metal::BufferList gateUpBuffers{').replace('(direct || plan.readsInPlace())','(direct || paired || plan.readsInPlace())')
 s=s.replace('  graph.add(kernel + (mixed ? "_gate_up_mixed" : "_gate_up") + slices','  const std::string pass = paired ? "_paired_gate_up" : mixed ? "_gate_up_mixed" : "_gate_up";\n  graph.add(kernel + pass + slices')
 s=s.replace('const bool split = !trellis && mma && std::ranges::all_of(formats, [&](uint32_t f) {\n    return moe_mma_split_format(f, plan.tileRows());\n  });','const bool split = !trellis && mma && (pairedInput(plan, weights) || std::ranges::all_of(formats, [&](uint32_t f) {\n    return moe_mma_split_format(f, plan.tileRows());\n  }));')
 s=s.replace('  addGather(graph, buffers, plan);','  if (!pairedInput(plan, weights)) addGather(graph, buffers, plan);').replace('if (!direct) addGather','if (!direct && !pairedInput(plan, weights)) addGather')
 assert s.count('pairedInput(')==5
 save(mo,s)
 s=file(kt,m2).replace('// On Apple7 through Apple9 a MoE','// On Apple9 a MoE').replace('test::require(plan.narrow() == (rows <= MOE_NARROW_ROWS)', 'test::require(plan.narrow() == (family == 9 && rows <= MOE_NARROW_ROWS)')
 save(kt,s)
 s=Path(gt).read_text().replace('{routed, routed, Q40, shared, shared, Q40});','{routed, routed, Q40, shared, shared, Q40}, rng);')
 save(gt,s)
if __name__=='__main__':pair()
