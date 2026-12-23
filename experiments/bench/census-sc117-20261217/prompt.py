"""从本机 oMLX 的默认 Python 语料构造本次固定的 32K 测试输入。请在 splash 仓库根目录运行。"""
import sys, hashlib
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from dev.benchmarks.chat_prompts import render,model_tokenizer
d=Path(__file__).resolve().parent
models=Path.home()/'Library/Application Support/Splash/models/.resolved'
corpus=Path('/Applications/oMLX.app/Contents/Resources/omlx/admin/bench_corpora/code_python.txt').read_text()
prefix="BENCH-00ff0a1be9234efe8acda7c923988fab "
for key in ['02bb803f86','d68e6c3c48']:
    tok=model_tokenizer(next(models.glob(key+'*')))
    ids=tok.encode(prefix+corpus[:260000],add_special_tokens=False)
    end=32822-len(render(tok,''))
    for _ in range(5):
        p=render(tok,tok.decode(ids[:end]))
        if len(p)==32822:break
        end+=32822-len(p)
    b=(' '.join(map(str,p))+'\n').encode()
    assert len(p)==32822 and hashlib.sha256(b).hexdigest()=='07eb903aa3d96b88dfd8eaaed856e251122df437f3c742843e5ad6a936198fd9'
    print(key,len(p),hashlib.sha256(b).hexdigest())
if (d/'omlx-python.ids').exists():
    assert (d/'omlx-python.ids').read_bytes()==b
else:
    (d/'omlx-python.ids').write_bytes(b)
