from pathlib import Path
import subprocess,textwrap
p=Path('trial/dev/tests/engine/gguf_moe_test.mm')
s=p.read_text()
old=subprocess.check_output(['git','-C','trial','show','HEAD:dev/tests/engine/gguf_moe_test.mm'],text=True)
i=s.index('int columnRuns(')
j=old.index('int columnRuns(')
s=s[:i]+old[j:old.index('\n}',j)+2]+s[s.index('\n}',i)+2:]
i=s.index('  // A down projection of the formats whose superblocks')
j=old.index('  const auto checkColumns =')
s=s[:i]+old[j:old.index('  return failures;',j)]+s[s.index('  return failures;',i):]
s=s.replace('    if (config.pairColumnLanes) {','    if (mmaTiles(backend)) {\n      config.pairColumnLanes = true;')
s=s.replace('    // A batch can put one row on routed experts and two on the shared expert.\n    // Pairing lanes on the one-row tiles must preserve every row of the batch.','    // Forcing the pairing flag at two rows must preserve the upstream dispatch and outputs.')
p.write_text(s)
p=Path('narrow/dev/tests/engine/gguf_moe_test.mm')
s=p.read_text()
a=s.index('    {\n      const Model m = makeModel(backend, shape, {Q4K, Q4K, Q40, Q80')
b=s.index('    }\n  }',a)
s=s[:a]+textwrap.indent(textwrap.dedent(s[a+6:b]),'    ')+s[b+6:]
p.write_text(s)
