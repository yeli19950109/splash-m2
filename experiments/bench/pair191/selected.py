from pathlib import Path
import subprocess,sys
d=Path(__file__).resolve().parent
def source(f,ref='56a2a493'):
 return subprocess.check_output(['git','show',ref+':'+f],cwd=d,text=True)
def choose(v):
 p=d/v
 def write(name,s):
  f=p/name
  if f.read_text()!=s:f.write_text(s)
 for f in ['runtime/ops/MoE.hpp','runtime/ops/KernelCalibration.hpp','runtime/metal/kernels/shared/moe_gguf_mma.metal']:
  write(f,source(f))
 f='runtime/ops/MoE.cpp'
 s=source(f)
 a=s.index('// With a single input row')
 b=s.index('// The expert passes over the grouped tiles',a)
 s=s[:a]+'''// One row supplies every route. Only these gate/up combinations have a measured win on the 38-core M2 Max.
// Q5_K routed with Q8_0 shared already splits K and must keep its existing reduction order.
bool pairedInput(const MoePlan &plan, const BlockMoeWeights &weights) {
  if (!plan.configuration().pairSingleRow || plan.rows() != 1 || plan.tileRows() != 8 ||
      plan.configuration().ggufTile != MoeGgufTile::Mma || plan.shape().sharedSlices != 1 ||
      plan.shape().gateSoftcap || plan.shape().hiddenSize % 64 != 0)
    return false;
  const uint32_t shared = weights.gate.shared.formatId;
  return weights.gate.routed.formatId == GGUF_FMT_Q4K && weights.up.routed.formatId == GGUF_FMT_Q4K &&
         weights.up.shared.formatId == shared && (shared == GGUF_FMT_Q4K || shared == GGUF_FMT_Q80);
}

'''+s[b:]
 s=s.replace('  const std::string pass = paired ?','  const char *pass = paired ?')
 s=s.replace('''  const bool split = !trellis && mma && (pairedInput(plan, weights) || std::ranges::all_of(formats, [&](uint32_t f) {
    return moe_mma_split_format(f, plan.tileRows());
  }));''','''  const bool split = !trellis && mma &&
                     (pairedInput(plan, weights) || std::ranges::all_of(formats, [&](uint32_t f) {
                        return moe_mma_split_format(f, plan.tileRows());
                      }));''')
 write(f,s)
 f='runtime/ops/KernelSelection.cpp'
 s=source(f).replace('''                         shape.sharedSlices == 1 && !shape.gateSoftcap && shape.hiddenSize % 64 == 0;''','''                         shape.sharedSlices == 1 && !shape.gateSoftcap && !shape.trellisExperts &&
                         shape.hiddenSize % 64 == 0;''')
 write(f,s)
 f='runtime/ops/ExecutionPlans.cpp'
 write(f,(p/f).read_text().replace('''    if (kernels.pricing) {
      config.pairColumnLanes = false;
      config.pairSingleRow = false;
    }''','''    if (kernels.pricing) config.pairSingleRow = false;'''))
 f='dev/tests/engine/kernel_selection_test.cc'
 write(f,source(f).replace('shape.sharedSlices == 1 && !shape.gateSoftcap && shape.hiddenSize % 64 == 0;', 'shape.sharedSlices == 1 && !shape.gateSoftcap && !shape.trellisExperts &&\n                              shape.hiddenSize % 64 == 0;'))
 f='dev/tests/engine/gguf_moe_test.mm'
 s=(p/f).read_text()
 a=s.index('  // Compare the two one-row paths')
 b=s.index('  const auto checkColumns =',a) if '  const auto checkColumns =' in s[a:] else s.index('  // A down projection of the formats',a)
 s=s[:a]+'''  // Force the single-row option even on a two-row step to check that the dispatch guard keeps its gather.
  if (mmaTiles(backend) && kSharedSlices == 1 && kHidden % 256 == 0) {
    const auto check = [&](Fmt gate, Fmt up, Fmt shared, uint32_t rows, bool expectPair) {
      const Model m = makeModel(backend, shape, {gate, up, Q40, shared, shared, Q40}, rng);
      const std::string label = formatNames(m) + " paired rows=" + std::to_string(rows);
      std::map<std::pair<uint32_t, uint32_t>, GateUp> products;
      Stats stats;
      MoeConfig config = moeConfig(backend, MoeExpertTile::M8);
      const MoeRun reference = runPlan(backend, m, b, MoE::plan(shape, rows, config), products, stats, label);
      config.pairSingleRow = true;
      const MoePlan plan = MoE::plan(shape, rows, config);
      const MoeRun result = runPlan(backend, m, b, plan, products, stats, label);
      failures += compareRepeat(reference, result, label);
      CommandGraph graph;
      splash::test::addMoeStep(graph, b.moe, m.weights, plan);
      bool paired = false, gathered = false;
      for (const ComputeDispatch &dispatch : graph.dispatches()) {
        paired |= dispatch.pipelineName.ends_with("_paired_gate_up");
        gathered |= dispatch.pipelineName == "moe_gather_rows";
      }
      require(paired == expectPair && gathered != expectPair, label + ": wrong gate/up or gather");
    };
    check(Q4K, Q4K, Q4K, 1, true);
    check(Q4K, Q4K, Q80, 1, true);
    check(Q4K, Q4K, Q80, 2, false);
    check(Q4K, Q4K, Q4K, 8, false);
    check(Q5K, Q5K, Q80, 1, false);
    check(Q4K, IQ4XS, Q80, 1, false);
    check(Q6K, Q6K, Q4K, 1, false);
    check(IQ4XS, IQ4XS, IQ4XS, 1, false);
    printf("single-row gate/up and upstream fallbacks checked against gathered rows\\n");
  }
'''+s[b:]
 if '    // Forcing the pairing flag at two rows' in s:
  a=s.index('    // Forcing the pairing flag at two rows')
  b=s.index('  };\n  // With Q4_0',a)
  s=s[:a]+s[b:]
 write(f,s)
if __name__=='__main__':
 for v in sys.argv[1:]:choose(v)
