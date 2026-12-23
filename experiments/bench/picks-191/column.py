from isolate import *
paths=subprocess.check_output(['git','-c','core.fsmonitor=false','diff','--name-only','HEAD'],text=True).splitlines()
for f in paths:
 if f.endswith('/linear_gguf_column.metal'):
  assert file(f,m2)==Path(f).read_text()
 elif f=='runtime/ops/LinearGguf.cpp':
  s=file(f)
  save(f,swap(s,file(f,m2),'    graph.add("gguf_column_u",','    specializeFormats(graph'))
 else:save(f,file(f))
