from pathlib import Path
p=Path('dev/tests/engine/gguf_projection_test.mm')
s=(Path('base')/p).read_text()
i=s.index('// A decode step of one or two live rows on the column tile')
s=s[:i]+'''// Run both grids on the same GPU and with the same unsplit plan. Compare the
// raw BF16 words, including the padding, after the hyper-connection low step.
void orderedColumns(MetalBackend &backend) {
  if (!backend.capabilities().isApple7Or8()) return;
  DeviceCapabilities device = backend.capabilities();
  device.gpuCoreCount = 38;
  const Linear wide(device, Int8Activations::Off, StepKind::Decode);
  device.gpuCoreCount = 8;
  const Linear reference(device, Int8Activations::Off, StepKind::Decode);
  constexpr uint32_t N = 256, K = 8192, columns = N + kPadding;
  uint32_t cases = 0;
  for (const Fmt f : tileFormats(LinearTile::GgufColumn)) {
    if (!testedFormat(f)) continue;
    const Tensor w = tensor(backend, f, N, K);
    const Projection down = projection({&w}, columns);
    for (const Inputs kind : {Inputs::Dense, Inputs::Sparse}) {
      const auto x = activations(kind, GGUF_COLUMN_ROWS, K);
      for (uint32_t rows : {1u, 2u}) {
        const auto input = storageRows(x, K, rows, kLaneRows);
        const auto plan = wide.plan(down, rows, LinearEpilogue::HyperLow);
        const std::string label = std::string(fmtName(f)) + " ordered columns, " + std::to_string(rows) + " rows";
        const auto apply = [&](const Linear &linear) {
          return run(backend, linear, plan, down, nullptr, input, {}, kPoisonNaN, N, label);
        };
        const Outcome expected = apply(reference), actual = apply(wide);
        if (expected.pipelines != std::vector<std::string>{"gguf_column_l"} ||
            actual.pipelines != std::vector<std::string>{"gguf_column_l_ordered"})
          fail(label + " did not exercise both grids");
        if (expected.output != actual.output) fail(label + " differs from the original reduction");
        ++cases;
      }
    }
  }
  section("ordered columns: " + std::to_string(cases) + " BF16 output buffers match the original bitwise");
}

'''+s[i:]
s=s.replace('      if (wants("column")) columnTile(backend, linear);','      if (wants("column")) columnTile(backend, linear);\n      if (wants("ordered")) orderedColumns(backend);').replace('// column, side-by-side, one-pass,','// column, ordered, side-by-side, one-pass,')
(Path('k4')/p).write_text(s)
