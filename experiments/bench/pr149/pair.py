from pathlib import Path
root=Path('build/pr149')
def read(f): return (root/'base'/f).read_text()
def write(f,s): (root/'pair'/f).write_text(s)
f='runtime/ops/KernelCalibration.hpp'
s=read(f).replace('  uint32_t softcapPrefillSmallTileRoutes = 1;', '  uint32_t softcapPrefillSmallTileRoutes = 1;\n  bool pairSingleRow = false;')
s=s.replace('    attention = kApple9Attention;', '''    // Only the 38-core Apple8 has measurements for the paired single-row pass.
    // A missing core count must leave the original grid and kernel in place.
    moe.pairSingleRow = device.appleGpuFamily == 8 && device.gpuCoreCount == 38;
    attention = kApple9Attention;''')
write(f,s)
f='runtime/ops/MoE.hpp'
write(f,read(f).replace('  bool chainedPasses = false;', '  bool chainedPasses = false;\n  bool pairSingleRow = false;'))
f='runtime/ops/KernelSelection.cpp'
write(f,read(f).replace('  config.ggufRouterTile = selectFloatTile', '  config.pairSingleRow = calibration.moe.pairSingleRow && rows == 1;\n  config.ggufRouterTile = selectFloatTile'))
f='runtime/ops/MoE.cpp'
s=read(f)
i=s.index('void addExperts(')
i=s.rindex('\n\n',0,i)
s=s[:i]+'''

// With a single input row, every routed expert and the shared expert read
// that same row. Pair lanes only for column formats whose normal pass sums
// whole groups in order. The split formats use a different reduction.
bool pairedInput(const MoePlan &plan, const BlockMoeWeights &weights) {
  const MoeShape shape = plan.shape();
  if (!plan.configuration().pairSingleRow || plan.rows() != 1 || plan.tileRows() != 8 ||
      plan.configuration().ggufTile != MoeGgufTile::Mma || shape.sharedSlices != 1 || shape.gateSoftcap ||
      shape.hiddenSize % 64 != 0)
    return false;
  const auto supported = [](uint32_t f) {
    return f == GGUF_FMT_Q4K || f == GGUF_FMT_Q6K || f == GGUF_FMT_IQ4XS;
  };
  return weights.gate.routed.formatId == weights.up.routed.formatId &&
         weights.gate.shared.formatId == weights.up.shared.formatId &&
         supported(weights.gate.routed.formatId) && supported(weights.gate.shared.formatId);
}'''+s[i:]
s=s.replace('  metal::BufferList gateUpBuffers{\n      (direct || plan.narrow()) ?', '''  const bool paired = pairedInput(plan, weights);
  metal::BufferList gateUpBuffers{
      (direct || paired || plan.narrow()) ?''').replace('  graph.add(kernel(gateUpPartitions) + (mixed ? "_gate_up_mixed" : "_gate_up") + slices + activation +\n                (direct ? "_routed8" : ""),','''  const std::string pass = paired ? "_paired_gate_up" : mixed ? "_gate_up_mixed" : "_gate_up";
  graph.add(kernel(gateUpPartitions) + pass + slices + activation + (direct ? "_routed8" : ""),''')
s=s.replace('const bool split = mma && std::ranges::all_of(formats,', 'const bool split = pairedInput(plan, weights) || (mma && std::ranges::all_of(formats,').replace('return moe_mma_split_format(f, plan.tileRows());\n  });','return moe_mma_split_format(f, plan.tileRows());\n  }));')
s=s.replace('  addGather(graph, buffers, plan);\n  addExperts(', '  if (!pairedInput(plan, weights)) addGather(graph, buffers, plan);\n  addExperts(').replace('    if (!direct) addGather(', '    if (!direct && !pairedInput(plan, weights)) addGather(')
write(f,s)
f='runtime/metal/kernels/shared/moe_gguf_mma.metal'
s=read(f)
signature=s[s.index('kernel void moe_expert_gguf_mma_gate_up('):s.index('  threadgroup half stage',s.index('kernel void moe_expert_gguf_mma_gate_up('))]
tile=s[s.index('  const uint t = moe_first',s.index('kernel void moe_expert_gguf_mma_gate_up(')):s.index('  static_assert(!Routes',s.index('kernel void moe_expert_gguf_mma_gate_up('))]
s+='''

// A single input row is every expert's input. The gate and up simdgroups
// each cover 16 columns. Lanes 0-15 add each even group then their partner's
// odd group, keeping the unsplit column's order (ops/MoE.cpp pairedInput).
'''+signature.replace('mma_gate_up','mma_m8_paired_gate_up')+tile.replace('<Shared>','<1>')+'''  static_assert(MOE_MMA_SPLIT == 2 && kSplitWidth == 16);
  threadgroup half2 table[kQuantPairTableEntries];
  threadgroup bfloat gate[kSplitWidth];
  const bool up = simd_group == 1;
  const MoeGgufSegment s = up ? us : gs;
  const uint column = group.x * kSplitWidth + simd_lane % kSplitWidth;
  float total = 0;
  moe_mma_grid_column<8, 4>(s.format, [&](auto f) {
    using F = decltype(f);
    quant_pair_table<F>(table, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
    for (uint g = simd_lane / kSplitWidth; g < K / 32; g += 2) {
      float one[1];
      column_dot<F, 1>(input, 1, K, s.w0, s.w1, s.meta, column, g, g + 1, table, one);
      total += one[0];
      total += simd_shuffle_down(one[0], kSplitWidth);
    }
  });
  const bfloat value = bfloat(total * moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0));
  if (!up && simd_lane < kSplitWidth) gate[simd_lane] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (up && simd_lane < kSplitWidth)
    output[ulong(tile.first_row) * N + column] = bfloat(float(value) * splash_silu(float(gate[simd_lane])));
}
'''
write(f,s)
