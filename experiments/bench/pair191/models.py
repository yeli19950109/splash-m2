from pathlib import Path
import json,os
d=Path(__file__).resolve().parent
roots={'SC117':next((d.parent/'sc117-abba-2df0440d/data/models/.resolved').glob('788476*')), 'Open':next((Path.home()/'Library/Application Support/Splash/models/.resolved').glob('02bb803*'))}
if __name__=='__main__':
 import sys,re,collections
 sys.path.insert(0,str(d/'candidate'))
 from install.gguf import Metadata
 for name,root in roots.items():
  layers=collections.defaultdict(dict)
  meta=json.loads((root/'model.json').read_text())
  for part in sorted((root/'target').glob('*.gguf')):
   print(name,part.name,part.stat().st_size,meta['files']['target/'+part.name]['digest'],part.resolve())
   if name=='Open':
    original=next((Path.home()/'.cache/huggingface/hub').glob('models--OpenUncensored--Qwen4-35*/snapshots/*/'+part.name))
    print('original',original.resolve(),os.path.samefile(original,part))
    assert os.path.samefile(original,part)
   for k,v in Metadata(part,tensors=True,values=False).tensors.items():
    if re.match(r'blk\.\d+\.ffn_(gate|up|down)_(shexp|exps)\.weight',k):
     _,layer,kind,_=k.split('.')
     layers[int(layer)][kind]=v
  print(name,collections.Counter(tuple(sorted(layers[i].items())) for i in range(40)))
 assert os.path.samefile(*(r/'draft/model.safetensors' for r in roots.values()))
