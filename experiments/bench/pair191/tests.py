from pathlib import Path
p=Path('dev/tests/engine/kernel_selection_test.cc')
s=p.read_text().replace('          const bool paired = family == 8 && cores == 38 && rows == 1 && step == StepKind::Decode &&\n                              shape.sharedSlices == 1 && !shape.gateSoftcap && shape.hiddenSize % 64 == 0;', '''          const bool single = step == StepKind::Decode && rows == 1 && !shape.trellisExperts &&
                              shape.hiddenSize % 64 == 0;
          test::require(plan.configuration().pairColumnLanes == (single && family < 9 && cores >= 24),
                        "column lane pairs must stay on one-row decode steps of wide Apple7/8 GPUs");
          const bool paired = single && family == 8 && cores == 38 && shape.sharedSlices == 1 && !shape.gateSoftcap;''')
p.write_text(s)
p=Path('dev/tests/engine/gguf_moe_test.mm')
s=p.read_text()
s=s[:s.index('  if (plan.configuration().pairSingleRow)')]+s[s.index('  for (const ComputeDispatch &dispatch : graph.dispatches()) {\n    const std::string_view pass',s.index('  if (plan.configuration().pairSingleRow)')):]
a=s.index('  // Exercise the direct single-row pass')
b=s.index('  // A down projection of the formats',a)
s=s[:a]+'''  // Compare the two one-row paths to the gathered upstream pass. Force both flags at two rows too:
  // an expert with one live route in a larger step still needs its own grouped input.
  if (mmaTiles(backend) && kHidden % 256 == 0) {
    const auto check = [&](Fmt gate, Fmt up, Fmt shared, bool dedicated, std::string_view expected, uint32_t rows = 1) {
      const Model m = makeModel(backend, shape, {gate, up, Q40, shared, shared, Q40}, rng);
      const std::string label = formatNames(m) + " paired rows=" + std::to_string(rows);
      std::map<std::pair<uint32_t, uint32_t>, GateUp> products;
      Stats stats;
      MoeConfig config = moeConfig(backend, MoeExpertTile::M8);
      const MoeRun reference = runPlan(backend, m, b, MoE::plan(shape, rows, config), products, stats, label);
      config.pairSingleRow = dedicated;
      config.pairColumnLanes = true;
      const MoePlan plan = MoE::plan(shape, rows, config);
      const MoeRun result = runPlan(backend, m, b, plan, products, stats, label);
      failures += compareRepeat(reference, result, label);
      CommandGraph graph;
      splash::test::addMoeStep(graph, b.moe, m.weights, plan);
      bool found = false, gathered = false;
      for (const ComputeDispatch &dispatch : graph.dispatches()) {
        found |= withoutSlices(dispatch.pipelineName) == expected;
        gathered |= dispatch.pipelineName == "moe_gather_rows";
      }
      require(found && gathered == (expected == "moe_expert_gguf_mma_m8_gate_up"), label + ": wrong gate/up or gather");
    };
    check(Q4K, Q4K, Q80, false, "moe_expert_gguf_mma_m8_columns_gate_up");
    check(Q4K, IQ4XS, Q80, false, "moe_expert_gguf_mma_m8_columns_gate_up_mixed");
    check(Q4K, Q4K, Q80, true, "moe_expert_gguf_mma_m8_gate_up", 2);
    check(Q5K, Q5K, Q80, true, "moe_expert_gguf_mma_m8_gate_up");
    if (kSharedSlices == 1) {
      for (const auto [routed, shared] : {std::pair{Q4K, Q4K}, {Q6K, Q4K}, {IQ4XS, IQ4XS}, {Q4K, IQ4XS},
                                          {Q4K, Q80}, {IQ4XS, Q80}, {Q6K, Q80}})
        check(routed, routed, shared, true, "moe_expert_gguf_mma_m8_paired_gate_up");
    }
    printf("single-row gate/up, mixed formats, split and two-row fallbacks checked against gathered rows\\n");
  }
'''+s[b:]
p.write_text(s)
