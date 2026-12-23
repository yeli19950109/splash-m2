from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
d=Path(__file__).resolve().parent
for p in sorted((d/'patches').glob('*.patch')):
 with TemporaryDirectory() as tmp:
  r=Path(tmp)
  for f in subprocess.check_output(['git','diff','--name-only','8f16763d',(d/(p.stem+'.commit')).read_text().strip()],cwd=d,text=True).splitlines():
   dst=r/f
   dst.parent.mkdir(exist_ok=True,parents=True)
   dst.write_bytes((d/'base'/f).read_bytes())
  subprocess.run(['git','apply','--no-index',p],cwd=tmp,check=True)
  for f in r.rglob('*'):
   if f.is_file(): assert f.read_bytes()==(d/p.stem/f.relative_to(r)).read_bytes(),f
  print(p.name,'OK')
