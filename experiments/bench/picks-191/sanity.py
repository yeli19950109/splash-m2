import subprocess,hashlib
from pathlib import Path
from collections import Counter
d=Path(__file__).resolve().parent
for v in ['base','single','inplace','lane','moe','col','all']:
 ref='8f16763d' if v=='base' else (d/(v+'.commit')).read_text().strip()
 tracked=subprocess.check_output(['git','ls-tree','-r',ref,'runtime','dev','Makefile'],cwd=d,text=True).splitlines()
 hashes={}
 for x in tracked:
  info,f=x.split('\t')
  data=(d/v/f).read_bytes()
  assert hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()==info.split()[-1],(v,f)
 for f in ['build/splash.metallib','build/engine-tests/decode-profile']:
  with (d/v/f).open('rb') as fobj:hashes[f]=hashlib.file_digest(fobj,'sha256').hexdigest()[:12]
 print(v,ref[:8],len(tracked),'files checked',*hashes.values())
