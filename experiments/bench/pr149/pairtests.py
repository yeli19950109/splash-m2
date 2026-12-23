from pathlib import Path
root=Path('build/pr149')
f='dev/tests/engine/gguf_moe_test.mm'
s=(root/'base'/f).read_text()
pos=s.index("  // A down projection of the formats whose superblocks")
s=s[:pos]+'''  // Exercise the direct single-row pass and the gathered fallback on
  // identical expert selections. A shared expert can have another format.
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
      const MoeRun gathered = run(false);
      failures += compareRepeat(gathered, run(true), formatNames(m) + " paired and gathered");
    }
  }
'''+s[pos:]
s=s.replace('  for (const ComputeDispatch &dispatch : graph.dispatches()) {\n    const std::string_view pass = withoutSlices(dispatch.pipelineName);','''  if (plan.configuration().pairSingleRow) {
    bool paired = false;
    for (const ComputeDispatch &dispatch : graph.dispatches()) {
      require(dispatch.pipelineName != "moe_gather_rows", label + ": single-row pass gathered its input");
      paired |= dispatch.pipelineName.ends_with("_paired_gate_up");
    }
    require(paired, label + ": missing paired gate/up");
  }
  for (const ComputeDispatch &dispatch : graph.dispatches()) {
    const std::string_view pass = withoutSlices(dispatch.pipelineName);''')
(root/'pair'/f).write_text(s)
f='dev/tests/engine/kernel_selection_test.cc'
s=(root/'base'/f).read_text().replace('          const bool inPlace = (family == 9', '''          test::require(plan.configuration().pairSingleRow == (family == 8 && cores == 38 && rows == 1),
                        "paired gate/up must stay on single-row steps of the 38-core Apple8");
          const bool inPlace = (family == 9''')
(root/'pair'/f).write_text(s)
