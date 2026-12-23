from pathlib import Path
from statistics import mean
import re
d=Path(__file__).resolve().parent
def record(f):
 s=(d/'runs'/(f+'.log')).read_text()
 def num(p):
    return re.search(p,s)[1]
 def col(p):
    return sum(float(x) for x in re.findall('^'+p+r'\S*\s+(?:~\s+)?\d+\s+[\d.]+\s+([\d.]+)',s,re.M))
 return dict(cycle=float(num(r'median fused gpu (\S+) ms')), digest=num('digest (\\w+)'), tok=float(num(r'(\S+) tokens per cycle')), captured=float(num(r', (\S+) ms as a captured')), prefill=float(num(r'rows: (\S+) ms')),gate=col(r'moe_expert_gguf_mma_m8_\S*gate_up'), gather=col('moe_gather_rows'), norm=col('hyper_connection_combine_norm'), low=col('gguf_column_l'),sparse=col('attention_q8_sparse'))
def pair(t,key,ids):
 files=[f'{t}-{key}-{i}' for i in ids]
 a,b=map(record,files)
 def avg(k):return mean((a[k],b[k]))
 return [f'[{a["cycle"]:.2f}](runs/{files[0]}.log)',f'[{b["cycle"]:.2f}](runs/{files[1]}.log)', f'{avg("cycle"):.3f}', f'{1000/avg("cycle"):.2f}' if t=='plain' else f'{avg("tok"):.2f}', *[f'{avg(k):.3f}' for k in ['captured','gate','gather','low','norm','sparse']], a['digest'] if a['digest']==b['digest'] else a['digest']+'/'+b['digest']]
def table(t,groups):
 hdr='单行 GPU tok/s' if t=='plain' else 'tokens/cycle'
 print(f'| 版本 | 第一轮 ms | 第二轮 ms | 平均 ms | {hdr} | 回放 ms | Gate/Up | Gather | HC down | 归一化 | 稀疏注意力 | 输出摘要 |')
 print('|'+'---|'*12)
 for name,key,ids in groups:
    try: print('| '+' | '.join([name]+pair(t,key,ids))+' |')
    except (FileNotFoundError,TypeError):print('| '+name+' | 进行中 |')
 print()
print('''# Splash #149 逐提交对照与 1.8.1 拆分验证

2026-12-14 · 38 核 M2 Max · 64 GB · Qwen4-35B-A3B Q4_K_M · DFlash2

以下各表使用单请求、2048 token 提示、INT8 KV 和 BF16 激活。每轮取 decode-profile 的融合 GPU 周期中位数，再取两轮算术平均。单行模式的 GPU tok/s 为 1000 除以平均毫秒数。DFlash2 表中的 tokens/cycle 是每轮接受的平均 token 数。回放和内核时间来自独立的 census，均以毫秒计，不与融合总时间相加。点击两轮毫秒数可读原始日志。零表示当轮没有命中这个内核。

## 原 PR 的提交归因

基线和三个累积提交依次为 A、B、C、D，依次测试 ABCDDCBA，每轮 48 周期、8 个回放周期。使用当前机器上的本地模型，不假设与历史测试的软硬件状态完全一致。旧版单行和部分草稿测试期间，另一个注意力正确性测试也在运行。小幅差异需要独立复查。

### 单行解码
''')
old=[(key,key,[1,2]) for key in ['353e4daf','0bf5035c','13124e0d','abc56339']]
table('plain',old)
print('### DFlash2\n')
table('draft',old)
print('''## 1.8.1 独立分支

顺序为基线、列投影、单行 MoE、单行 MoE、列投影、基线。每轮 48 周期，8 个回放周期。每个改动单独基于 26030393。
''')
table('plain',[('上游 26030393','base',[11,12]), ('Split-K efeab6e1','split',[5,6]),('单行 Gate/Up 3f7ae6cc','finalmoe',[1,2])])
print('''## 1.8.1 多行 MoE 复查

固定 16 行验证步，ABBA，每轮 48 周期。这里的旧 MoE 是将原 m2max 的多行策略单独移植到 1.8.1 的实验版。
''')
table('rows16',[('上游','base',[1,2]),('旧 MoE','moe',[1,2])])
print('''## 1.8.1 初筛

每轮 16 周期，4 个回放周期。归一化、稀疏注意力均分别与上游交叉。部分初筛与编译并行，主要观察内核方向。归一化试验在新版运行时上换回旧 staged 计算，两个版本的归约顺序不同。涉及输出摘要变化的结果要结合数值测试判断，不能直接用接受率推断算子加速。\n''')
for t in ['plain','draft']:
 print('### '+('单行' if t=='plain' else 'DFlash2')+'\n')
 table(t,[('上游对照 1','base',[1,2]),('旧 staged norm','norm',[1,2]),('上游对照 2','base',[3,4]),('本地 INT8 暂存','sparse',[1,2]),('上游对照 3','base',[7,8]),('原多行 MoE','moe',[1,2]),('仅 Split-K','split',[1,2])])
print('''## 复现参数

```sh
build/engine-tests/decode-profile build/splash.metallib "$MODEL_ROOT" \\
  --widths 1 --kv-format int8 --prompt-tokens 2048 --cycles 48 --verify-rows all \\
  --attribute off --census on --census-cycles 8 --activations bf16 --plain 1
```

DFlash2 使用相同命令并去掉 `--plain 1`。16 行对照将其替换为 `--step-rows 16`。完整原始日志位于 [runs](runs/)。''')
