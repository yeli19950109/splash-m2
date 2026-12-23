from pathlib import Path
root=Path("build/pr149")
def read(f):return (root/'base'/f).read_text()
def write(f,s): (root/'column'/f).write_text(s)
f='runtime/metal/kernels/decode/linear_gguf_column.metal'
s=read(f).replace('template <GgufEpilogue Ep, bool GateUp, class Out>', 'template <GgufEpilogue Ep, bool GateUp, class Out, ushort Rows = GGUF_COLUMN_ROWS>').replace('constexpr ushort Rows = GGUF_COLUMN_ROWS, Tensors =', 'constexpr ushort Tensors =')
s=s.replace('GGUF_COLUMN_PLAIN(Name, Ep, Out)', 'GGUF_COLUMN_PLAIN(Name, Ep, Out, Rows)').replace('project<Ep, false, Out>', 'project<Ep, false, Out, Rows>')
for ep,name,out in [('EpNone','a','bfloat'),('EpNone','a_f32','float'),('EpHyperLow','l','bfloat')]:
 old=f'GGUF_COLUMN_PLAIN(gguf_column_{name}, {ep}, {out})'
 s=s.replace(old,old[:-1]+', GGUF_COLUMN_ROWS)\n'+old[:-1].replace(name+',',name+'_m1,')+', 1)')
s=s.replace('#define GGUF_COLUMN_PLAIN','// Apple7/8 run the m1 instances for a single live row. Each weight load then feeds one accumulator.\n#define GGUF_COLUMN_PLAIN')
s=s.replace('gguf_column_a, EpNone, bfloat, 1)', 'gguf_column_a_m1, EpNone, bfloat, 1)')
start=s.index('kernel void gguf_column_fused(')
end=s.index('#undef GGUF_COLUMN_PLAIN')
fused=s[start:end]
s=s[:end]+fused.replace('gguf_column_fused(', 'gguf_column_fused_m1(').replace('project<EpNone, false, bfloat>', 'project<EpNone, false, bfloat, 1>')+s[end:]
src=Path(f).read_text()
hyper=src[src.index('struct SharedHyperMix'):src.index('} // namespace gguf_column')]
helper=src[src.index('template <class F, ushort Rows>'):src.index('template <GgufEpilogue Ep')]
hyper=hyper.replace('project_hyper_mix(', 'project_hyper_mix_mma(')
kernel=src[src.index('kernel void gguf_column_u('):src.index('// A fused projection\'s segments in one dispatch')].replace('gguf_column_u(', 'gguf_column_u_mma(').replace('project_hyper_mix(', 'project_hyper_mix_mma(')
s=s.replace('} // namespace gguf_column',helper+hyper+'} // namespace gguf_column').replace('// A fused projection\'s segments in one dispatch',kernel+'// A fused projection\'s segments in one dispatch')
write(f,s)
f='runtime/ops/LinearGguf.cpp'
s=read(f)
i=s.index('  const auto add =',s.index('void Linear::addGgufColumn'))
s=s[:i]+'''  const bool single = mma() && w.rows == 1;
'''+s[i:]
s=s.replace('graph.add("gguf_column_fused",','graph.add(single ? "gguf_column_fused_m1" : "gguf_column_fused",').replace('graph.add("gguf_column_u",', '''const uint32_t threads = mma() ? HYPER_CONNECTION_MAXIMUM_STREAMS * 32u : GGUF_COLUMN_THREADS;
    graph.add(mma() ? "gguf_column_u_mma" : "gguf_column_u",''').replace('{hidden / GGUF_COLUMN_COLUMNS, 1, 1}, {GGUF_COLUMN_THREADS, 1, 1}', '{hidden / GGUF_COLUMN_COLUMNS, 1, 1}, {threads, 1, 1}').replace('    add(w.epilogue == LinearEpilogue::HyperLow ? "gguf_column_l" : kernelInstance("gguf_column_a", plan.destination()),','''    std::string name = w.epilogue == LinearEpilogue::HyperLow ? "gguf_column_l" : kernelInstance("gguf_column_a", plan.destination());
    if (single) name += "_m1";
    add(std::move(name),''')
write(f,s)
f='dev/tests/engine/linear_plan_test.mm'
s=read(f).replace('void columnPlans() {','''void columnPlans() {
  // Qwen4's narrow hyper-connection projection needs more K partitions on wide Apple7/8 GPUs.
  for (const uint32_t family : {7u, 8u}) {
    const Linear linear = gpu(family, 38, StepKind::Decode);
    for (uint32_t rows : {1u, 2u}) {
      const auto splits = [&](uint32_t n, uint32_t format) {
        return linear.plan({{n, 8192}, rows, LinearEpilogue::None}, blockProjection(n, 8192, 1, format))
            .configuration().splits;
      };
      require(splits(256, GGUF_FMT_BF16) == 4 && splits(256, GGUF_FMT_Q80) == 8 &&
                  splits(2048, GGUF_FMT_Q4K) == 1,
              "Apple7/8 column partitions must fill narrow grids and leave wide Q4_K grids whole");
    }
  }''')
write(f,s)
