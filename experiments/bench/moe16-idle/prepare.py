from pathlib import Path
out=Path.cwd()
src=Path.home()/'.codex/worktrees/splash-181-moe16/splash-m2/build/retest'
for v in 'ABC':
    if not (out/v).exists(): (out/v).symlink_to(src/v)
s=(src/'run.py').read_text().replace('splash-engine','splash-engine splash llama-server ollama-runner trace-base trace-fixed trace-before trace-combined')
s=s.replace('def run(tag', '''def sample():
    data=sp.check_output(['ioreg','-r','-c','AGXAccelerator','-l'],text=True)
    return int(re.search(r'"Device Utilization %"=(\\d+)', data)[1])
def run(tag''').replace('while busy():','while busy() or (gpu:=sample())>=45:').replace("tag,v,'attempt'","tag,v,'gpu',gpu,'attempt'")
(out/'run.py').write_text(s)
