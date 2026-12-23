from pathlib import Path
import sys,collections,re
from bench import root,d
sys.path.insert(0,str(d/'base'))
from install.gguf import Metadata
counts=collections.Counter()
for part in sorted((root/'target').glob('*.gguf')):
    data=Metadata(part,tensors=True,values=False)
    for name,kind in data.tensors.items():
        if 'ffn_' in name:counts[(re.sub(r'blk\.\d+\.','',name),kind,str(data.extents[name]))]+=1
for k,num in sorted(counts.items()):print(num,*k)
