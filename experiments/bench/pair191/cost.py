from pathlib import Path
import sys
for v in sys.argv[1:]:
 def edit(name,old,new):
  p=Path(v)/'runtime'/name
  s=p.read_text()
  assert s.count(old)==1
  p.write_text(s.replace(old,new))
 edit('ops/ExecutionPlans.hpp','  bool trellis = false;','''  bool trellis = false;
  // Warm the one-row paired pipeline separately, but retain the upstream cost classes for verification.
  bool pricing = false;''')
 edit('ops/ExecutionPlans.cpp','    const std::tuple key{tile, tileRows, second,','''    // A one-row-only class is omitted by StepCosts as anchor-only, losing the first point of a rising class.
    // Ignore pairing only for pricing. Warmup still needs both the paired and the original gate/up pipelines.
    if (kernels.pricing) {
      config.pairColumnLanes = false;
      config.pairSingleRow = false;
    }
    const std::tuple key{tile, tileRows, second,''')
 edit('model/Runtime.cpp','    pricedKernels.trellis = trellis;', '    pricedKernels.trellis = trellis;\n    pricedKernels.pricing = true;')
