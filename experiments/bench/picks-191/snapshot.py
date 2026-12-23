from pathlib import Path
import subprocess,sys,shutil
root=Path(__file__).resolve().parent
v=sys.argv[1]
t=root/v
if not t.exists():subprocess.run(['cp','-cRp',root/'base',t],check=True)
ref=sys.argv[2] if len(sys.argv)>2 else 'HEAD'
diff=subprocess.check_output(['git','diff','--name-only','8f16763d',ref],text=True).splitlines()
for f in diff:
 assert f.startswith(('runtime/','dev/tests/engine/'))
 content=subprocess.check_output(['git','show',ref+':'+f])
 if (t/f).read_bytes()!=content:(t/f).write_bytes(content)
(root/(v+'.commit')).write_bytes(subprocess.check_output(['git','rev-parse',ref]))
print(v,diff)
