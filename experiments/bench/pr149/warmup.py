from pathlib import Path
d=Path('build/pr149/finalmoe')
p=d/'runtime/ops/ExecutionPlans.cpp'
s=p.read_text().replace('             uint32_t, uint32_t, uint32_t, bool, bool, uint32_t, uint32_t> last{};', '             bool, uint32_t, uint32_t, uint32_t, bool, bool, uint32_t, uint32_t> last{};').replace('                         uint32_t(config.gateUpPartitions)', '                         config.pairSingleRow, uint32_t(config.gateUpPartitions)').replace('is narrow (MoePlan::narrow), which runs no gather. Its router\'s tile changes', 'is narrow (MoePlan::narrow) or pairs lanes for one input row. Its router\'s tile changes')
p.write_text(s)
p=d/'runtime/ops/KernelSelection.cpp'
s=p.read_text().replace('  config.pairSingleRow = calibration.moe.pairSingleRow && rows == 1;', '''  config.pairSingleRow = calibration.moe.pairSingleRow && step == StepKind::Decode && rows == 1 &&
                         shape.sharedSlices == 1 && !shape.gateSoftcap && shape.hiddenSize % 64 == 0;''')
p.write_text(s)
p=d/'dev/tests/engine/kernel_selection_test.cc'
s=p.read_text().replace('          test::require(plan.configuration().pairSingleRow == (family == 8 && cores == 38 && rows == 1),','''          const bool paired = family == 8 && cores == 38 && rows == 1 && step == StepKind::Decode &&
                              shape.sharedSlices == 1 && !shape.gateSoftcap && shape.hiddenSize % 64 == 0;
          test::require(plan.configuration().pairSingleRow == paired,''')
p.write_text(s)
