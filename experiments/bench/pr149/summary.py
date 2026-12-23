from pathlib import Path
import re,sys
print('case               prefill   cycle  captured   digest    tok    gate   down   gath  sparse   norm   col_l  col_u   fused   head')
for f in sorted(Path('build/pr149/runs').glob('*.log'), key=lambda p:p.stat().st_mtime):
 s=f.read_text()
 def num(p):
    m=re.search(p,s)
    return m[1] if m else '-'
 def col(p):
    return '%.3f'%sum(float(x) for x in re.findall('^'+p+r'\S*\s+(?:~\s+)?\d+\s+[\d.]+\s+([\d.]+)',s,re.M))
 if 'fused census' in s:
    print(f.stem.ljust(19),num(r'rows: (\S+) ms'),num(r'median fused gpu (\S+) ms').rjust(7),num(r', (\S+) ms as a captured').rjust(7),num('digest (........)').rjust(10),num(r'(\S+) tokens per cycle').rjust(6),*[col(i).rjust(6) for i in ['moe_expert_gguf_mma_m8_\\S*gate_up','moe_expert_gguf_mma_m8_down','moe_gather_rows','attention_q8_sparse','hyper_connection_combine_norm','gguf_column_l','gguf_column_u','gguf_column_fused','gguf_column_a_f32']])
