from pathlib import Path
import subprocess
def original(f):
 return subprocess.check_output(['git','show','3f7ae6cc:'+f]).decode()
def replace(f,a,b):
 p=Path(f)
 s=p.read_text()
 assert s.count(a)==1,(f,a)
 p.write_text(s.replace(a,b))
def transplant(f,start,end,before,fn=lambda x:x):
 src=original(f)
 block=src[src.index(start):src.index(end,src.index(start))]
 replace(f,before,fn(block)+before)
subprocess.run(['git','apply','--whitespace=error','-'],input=subprocess.check_output(['git','diff','26030393','3f7ae6cc','--','runtime/ops/ExecutionPlans.cpp','runtime/metal/kernels/shared/moe_gguf_mma.metal']),check=True)
cal='runtime/ops/KernelCalibration.hpp'
cfg='runtime/ops/MoE.hpp'
for f in (cal,cfg):
 replace(f,'  bool pairColumnLanes = false;', '''  bool pairColumnLanes = false;
  // Dedicated single-row pass, independent of the general per-tile lane pairing.
  bool pairSingleRow = false;''')
replace(cal,'    moe.pairColumnLanes = cores >= kApple7PairColumnFromCores;', '''    moe.pairColumnLanes = cores >= kApple7PairColumnFromCores;
    moe.pairSingleRow = device.appleGpuFamily == 8 && device.gpuCoreCount == 38;''')
transplant('runtime/ops/KernelSelection.cpp','  config.pairSingleRow =','  config.ggufRouterTile =','  config.ggufRouterTile = selectFloatTile')
f='runtime/ops/MoE.cpp'
transplant(f,'// With a single input row,','// The expert passes over the grouped tiles','// The expert passes over the grouped tiles',lambda s:s.replace('!plan.configuration().pairSingleRow || plan.rows() != 1 || plan.tileRows() != 8 ||','!plan.configuration().pairSingleRow || !plan.narrow() || plan.rows() != 1 ||'))
replace(f,'  metal::BufferList gateUpBuffers{','  const bool paired = pairedInput(plan, weights);\n  metal::BufferList gateUpBuffers{')
replace(f,'''      weights.expertScales, scratch.groupedRoutes};
  graph.add(kernel(gateUpPartitions) + (mixed ? "_gate_up_mixed" : "_gate_up") + slices + activation +
                (direct ? "_routed8" : ""),''','''      weights.expertScales};
  // The dedicated kernel reads the only input row directly. Other passes
  // keep grouped routes in slot 12 for the in-place multi-row path.
  if (!paired) gateUpBuffers.push_back(scratch.groupedRoutes);
  const std::string pass = paired ? "_paired_gate_up" : mixed ? "_gate_up_mixed" : "_gate_up";
  graph.add(kernel(gateUpPartitions) + pass + slices + activation + (direct ? "_routed8" : ""),''')
replace(f,'                     (supports(moe_mma_split_format) ||','                     (pairedInput(plan, weights) || supports(moe_mma_split_format) ||')
f='dev/tests/engine/kernel_selection_test.cc'
transplant(f,'          const bool paired = family == 8','          const bool inPlace = (family == 9','          const bool inPlace = rows <= 8')
f='dev/tests/engine/gguf_moe_test.mm'
replace(f,'    constexpr uint32_t params = 13;', '    const uint32_t params = pass.ends_with("_paired_gate_up") ? 12 : 13;')
replace(f,'''  const auto checkColumns = [&](Fmt gateUp, Fmt down) {''','''  // Compare the dedicated single-row pass with this branch's existing
  // in-place pass, including a shared expert in a different format.
  if (mmaTiles(backend) && kSharedSlices == 1 && kHidden >= 512 && kHidden % 256 == 0) {
    for (const auto [routed, shared] : {std::pair{Q4K, Q4K}, {Q6K, Q4K}, {IQ4XS, IQ4XS}, {Q4K, IQ4XS}}) {
      const Model m = makeModel(backend, shape, {routed, routed, Q40, shared, shared, Q40});
      std::map<std::pair<uint32_t, uint32_t>, GateUp> products;
      Stats stats;
      MoeConfig config = moeConfig(backend, MoeExpertTile::M8);
      const auto run = [&](bool paired) {
        config.pairSingleRow = paired;
        return runPlan(backend, m, b, MoE::plan(shape, 1, config), products, stats, formatNames(m));
      };
      const MoeRun previous = run(false);
      failures += compareRepeat(previous, run(true), formatNames(m) + " dedicated and general gate/up");
    }
  }
  const auto checkColumns = [&](Fmt gateUp, Fmt down) {''')
transplant(f, '  if (plan.configuration().pairSingleRow) {','  for (const ComputeDispatch &dispatch : graph.dispatches()) {\n    const std::string_view pass', '  for (const ComputeDispatch &dispatch : graph.dispatches()) {\n    const std::string_view pass')
