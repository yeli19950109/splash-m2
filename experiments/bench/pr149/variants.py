from pathlib import Path
import shutil,subprocess
d=Path('build/pr149')
def take(v,*files):
 for f in files: shutil.copyfile(f,d/v/f)
n='runtime/metal/kernels/shared/hyper_connection.metal'
(d/'norm'/n).write_text('#define HYPER_CONNECTION_NORM_QUARTER_THREADS 1024u\n'+subprocess.check_output(['git','show','388f064a:'+n]).decode())
p=d/'norm/runtime/ops/HyperConnection.cpp'
s=p.read_text()
pos=s.index('  // Decode\'s few rows run')
p.write_text(s[:pos]+'''  if (injects && rows <= 28) {
    graph.add(std::string(combines ? "hyper_connection_combine_norm_staged_" : "hyper_connection_norm_staged_") + std::to_string(shape.hidden),
              std::move(bindings), hyperParams(shape, rows, injects), {rows, 1, 1}, {1024, 1, 1});
    return;
  }
'''+s[pos:].replace('if (rows > HYPER_CONNECTION_NORM_STREAM_ROWS)', 'if (rows > 28 || !injects)'))
take('sparse','runtime/metal/kernels/shared/sparse_attention.metal','runtime/metal/kernels/common/paged_attention_sgf.h','runtime/metal/kernels/common/sparse_attention_sgf.h')
take('moe','runtime/metal/abi/MoE.h','runtime/metal/kernels/common/gguf_column_tile.h','runtime/metal/kernels/shared/moe_gguf_mma.metal','runtime/ops/MoE.cpp','runtime/ops/MoE.hpp','runtime/ops/KernelSelection.cpp','dev/tests/engine/gguf_moe_test.mm','dev/tests/engine/kernel_selection_test.cc')
f='runtime/ops/KernelCalibration.hpp'
base=(d/'base'/f).read_text()
local=Path(f).read_text()
def column(s):
 return s[s.index('// Apple7/8\'s column tile splits'):s.index('// Apple7/8 decode on the register')]
(d/'moe'/f).write_text(local.replace(column(local),'').replace('    .columnSplits = kApple7ColumnLaw,\n','').replace('            kApple7Gdn, kHyperNorm,\n            device.memoryBytesPerSecond, true};','            kApple7Gdn, kHyperNorm, device.memoryBytesPerSecond, true};'))
(d/'column'/f).write_text(base.replace('// Apple7/8 decode on the register',column(local)+'// Apple7/8 decode on the register').replace('kApple7Projection{\n','kApple7Projection{\n    .columnSplits = kApple7ColumnLaw,\n'))
