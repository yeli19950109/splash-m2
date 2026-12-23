from pathlib import Path
def edit(fn,x,y):
 p=Path(fn)
 s=p.read_text()
 assert s.count(x)==1,(fn,x)
 p.write_text(s.replace(x,y))
cal='runtime/ops/KernelCalibration.hpp'
kc='runtime/ops/KernelSelection.cpp'
mo='runtime/ops/MoE.cpp'
mh='runtime/ops/MoE.hpp'
mt='runtime/metal/kernels/shared/moe_gguf_mma.metal'
for f in (cal,mh):
 edit(f,'  bool pairSingleRow = false;', '''  // One decode row only. Prefer the dedicated pass for matching gate/up formats on the 38-core M2 Max.
  bool pairColumnLanes = false;
  bool pairSingleRow = false;''')
edit(cal,'''    // Only the 38-core Apple8 has measurements for the paired single-row pass.
    // A missing core count must leave the original grid and kernel in place.''','''    if (device.appleGpuFamily == 7) moe = kApple7Moe;
    // The column pass doubles its grid on wide GPUs. Leave unknown core counts on the original grid.
    moe.pairColumnLanes = device.gpuCoreCount >= 24;''')
edit(cal,'device.appleGpuFamily == 7 ? kApple7Moe : moe, kApple10Draft','moe, kApple10Draft')
edit(kc,'''  config.pairSingleRow = calibration.moe.pairSingleRow && step == StepKind::Decode && rows == 1 &&
                         shape.sharedSlices == 1 && !shape.gateSoftcap && shape.hiddenSize % 64 == 0;
''','')
edit(kc,'''  // A decode step of at most the decode tiles' rows (kMaximumDecodeTileRows,''','''  // Check the whole step, not a tile's live rows. Even a one-route tile of a larger step needs the gather.
  if (step == StepKind::Decode && rows == 1 && config.ggufTile == MoeGgufTile::Mma &&
      config.expertTile == MoeExpertTile::M8 && !shape.trellisExperts && shape.hiddenSize % 64 == 0) {
    config.pairColumnLanes = calibration.moe.pairColumnLanes;
    config.pairSingleRow = calibration.moe.pairSingleRow && shape.sharedSlices == 1 && !shape.gateSoftcap;
  }
  // A decode step of at most the decode tiles' rows (kMaximumDecodeTileRows,''')
s=Path(mo).read_text()
s=s[:s.index('// With a single input row')]+'''enum class Pairing { None, Columns, Dedicated };

// The two projections of each expert may use different formats. Absent shared slices repeat the routed formats,
// just like the gate/up function constants.
std::array<uint32_t, 4> gateFormats(const MoePlan &plan, const BlockMoeWeights &weights) {
  const bool shared = plan.shape().sharedSlices != 0;
  return {weights.gate.routed.formatId, shared ? weights.gate.shared.formatId : weights.gate.routed.formatId,
          weights.up.routed.formatId, shared ? weights.up.shared.formatId : weights.up.routed.formatId};
}

// Pair adjacent groups only on passes that sum them in order. In particular Q4_K with a Q8_0 shared expert
// is unsplit, whereas Q5_K with Q8_0 already splits K and must keep its original reduction.
Pairing pairing(const MoePlan &plan, const BlockMoeWeights &weights) {
  const auto &config = plan.configuration();
  if ((!config.pairColumnLanes && !config.pairSingleRow) || plan.rows() != 1 || plan.tileRows() != 8 ||
      config.ggufTile != MoeGgufTile::Mma || plan.shape().hiddenSize % 64 || weights.gate.routed.isTrellis())
    return Pairing::None;
  const auto formats = gateFormats(plan, weights);
  const auto &[gate, sharedGate, up, sharedUp] = formats;
  const auto supported = [](uint32_t f) { return f == GGUF_FMT_Q4K || f == GGUF_FMT_Q6K || f == GGUF_FMT_IQ4XS; };
  if (config.pairSingleRow && plan.shape().sharedSlices == 1 && !plan.shape().gateSoftcap &&
      gate == up && sharedGate == sharedUp && supported(gate) && (supported(sharedGate) || sharedGate == GGUF_FMT_Q80))
    return Pairing::Dedicated;
  if (config.pairColumnLanes &&
      std::ranges::all_of(formats, [](uint32_t f) { return f != GGUF_FMT_Q20 && moe_mma_column_format(f, 8); }) &&
      !std::ranges::all_of(formats, [](uint32_t f) { return moe_mma_split_format(f, 8); }))
    return Pairing::Columns;
  return Pairing::None;
}

'''+s[s.index('// The expert passes over the grouped tiles'):]
s=s.replace('const bool paired = pairedInput(plan, weights);','const Pairing pair = pairing(plan, weights);')
s=s.replace('direct || paired ||','direct || pair != Pairing::None ||')
s=s.replace('  const std::string pass = paired ? "_paired_gate_up" : mixed ? "_gate_up_mixed" : "_gate_up";\n  graph.add(kernel + pass + slices + activation + (direct ? "_routed8" : ""),','''  const char *pass = pair == Pairing::Dedicated ? "_paired_gate_up"
                     : pair == Pairing::Columns ? (mixed ? "_columns_gate_up_mixed" : "_columns_gate_up")
                                                : (mixed ? "_gate_up_mixed" : "_gate_up");
  graph.add(kernel + pass + slices + activation + (direct ? "_routed8" : ""),''')
s=s.replace('!pairedInput(plan, weights)','pairing(plan, weights) == Pairing::None')
s=s[:s.index('  const uint32_t gf = shape.sharedSlices')]+'''  const bool split = !trellis && mma &&
                     (pairing(plan, weights) != Pairing::None ||
                      std::ranges::all_of(gateFormats(plan, weights), [&](uint32_t f) {
                        return moe_mma_split_format(f, plan.tileRows());
                      }));
'''+s[s.index("  // A streamed block's passes run around"):]
s=s.replace('  const std::array<uint32_t, 4> gateUpFormats =\n      passFormats<4>({gate.routed.formatId, gate.shared.formatId, up.routed.formatId, up.shared.formatId});','  const auto gateUpFormats = passFormats<4>(gateFormats(plan, weights));')
Path(mo).write_text(s)
p=Path(mt)
s=p.read_text()
i=s.index('// A single input row')
a,b=s[:i],s[i:]
b=b.replace('ops/MoE.cpp pairedInput','ops/MoE.cpp pairing').replace('kernel void moe_expert_gguf_mma_m8_paired_gate_up(','''template <uint Shared, bool Mixed, bool Dedicated = false>
kernel void moe_expert_gguf_mma_paired_gate_up(''').replace('moe_gguf_segment<1>', 'moe_gguf_segment<Shared>')
b=b[:b.index('  threadgroup half2 table[')]+'''  threadgroup half2 tables[(Mixed ? 2 : 1) * kQuantPairTableEntries];
  threadgroup bfloat gate[kSplitWidth];
  const bool up = simd_group == 1;
  const MoeGgufSegment s = up ? us : gs;
  const uint column = group.x * kSplitWidth + simd_lane % kSplitWidth;
  const uint tid = simd_group * 32 + simd_lane;
  // Both simdgroups must participate in each table's barrier, even when gate and up have different formats.
  if constexpr (Mixed) {
    moe_mma_grid_column<8, 4>(gs.format, [&](auto f) {
      quant_pair_table<decltype(f)>(tables, tid, GGUF_STAGED_THREADS);
    });
    moe_mma_grid_column<8, 4>(us.format, [&](auto f) {
      quant_pair_table<decltype(f)>(tables + kQuantPairTableEntries, tid, GGUF_STAGED_THREADS);
    });
  }
  threadgroup half2 *table = tables + (Mixed && up ? kQuantPairTableEntries : 0);
  float total = 0;
  moe_mma_grid_column<8, 4>(s.format, [&](auto f) {
    using F = decltype(f);
    if constexpr (!Mixed) quant_pair_table<F>(table, tid, GGUF_STAGED_THREADS);
    for (uint g = simd_lane / kSplitWidth; g < K / 32; g += 2) {
      float one[1];
      column_dot<F, 1, !Dedicated>(input, 1, K, s.w0, s.w1, s.meta, column, g, g + 1, table, one);
      total += one[0];
      total += simd_shuffle_down(one[0], kSplitWidth);
    }
  });
  const bfloat value = bfloat(total * moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0));
  if (!up && simd_lane < kSplitWidth) gate[simd_lane] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (up && simd_lane < kSplitWidth) {
    const float u = float(value), g = float(gate[simd_lane]);
    const float product = Shared == 0 ? SoftcappedSwiglu<4, 25>::value(u, g) : u * splash_silu(g);
    output[ulong(tile.first_row) * N + column] = bfloat(product);
  }
}

template [[host_name("moe_expert_gguf_mma_m8_paired_gate_up")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_paired_gate_up<1, false, true>;
#define MOE_PAIRED_COLUMNS(S, Suffix)                                                                                 \\
  template [[host_name("moe_expert_gguf_mma_m8_columns_gate_up" Suffix)]] kernel MoeExpertGgufMmaGateUpKernel         \\
      moe_expert_gguf_mma_paired_gate_up<S, false>;                                                                  \\
  template [[host_name("moe_expert_gguf_mma_m8_columns_gate_up_mixed" Suffix)]] kernel MoeExpertGgufMmaGateUpKernel   \\
      moe_expert_gguf_mma_paired_gate_up<S, true>;
MOE_PAIRED_COLUMNS(1, "")
MOE_PAIRED_COLUMNS(2, "_s2")
MOE_PAIRED_COLUMNS(0, "_s0_softcap4_25")
#undef MOE_PAIRED_COLUMNS
'''
p.write_text(a+b)
