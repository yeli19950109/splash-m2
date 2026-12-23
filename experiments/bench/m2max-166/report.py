from pathlib import Path
from statistics import mean
import re, json
d=Path(__file__).resolve().parent
exec((d/'stats.py').read_text().split("print('Variant")[0])
print("""# m2max 合并 #166 和 #167 的验证记录

2026-12-14 · Apple M2 Max 38 核 GPU · 64 GB · OpenUncensored Qwen4-35B-A3B Q4_K_M · DFlash2 · INT8 KV

## 引擎对照

A 为原分支 `fde4e64a`，B 为同步 [#166](https://github.com/paperniuk/splash/pull/166) 的 `3ffb048b`，C 为继续同步 [#167](https://github.com/paperniuk/splash/pull/167) 的 `2b851e15`。单行按 ABCCBA 顺序测试，DFlash2 和 16 行按 ACCA。单请求、2,048 token 提示、BF16 激活、每轮 48 个周期、`--verify-rows all`。每轮取融合 GPU 周期中位数，再取两轮均值。单行 GPU 吞吐为 1,000 除以平均毫秒数。下投影和 Gate/Up 时间来自 8 次 census 回放，不能直接相加来推断整轮速度。

| 场景 | 版本 | 第一轮 ms | 第二轮 ms | 平均 ms | 单行 tok/s | 下投影 ms | Gate/Up ms | 输出摘要 |
|---|---|---:|---:|---:|---:|---:|---:|---|""")
for mode,case in [('plain','单行'),('draft','DFlash2'),('rows16','16 行验证')]:
 for key,label in [('before','A'),('ordered','B'),('combined','C')]:
  if mode!='plain' and label=='B':continue
  files=sorted((d/'runs').glob(f'{mode}-{key}-*.log'))
  if len(files)!=2 or any('fused census' not in f.read_text() for f in files):continue
  a,b=map(row,files)
  f,g=files
  assert a[-1]==b[-1]
  ms=mean([a[0],b[0]])
  tok=f'{1000/ms:.2f}' if mode=='plain' else '—'
  low=f'{(a[3]+b[3])/2:.3f}' if a[3] else '—'
  print(f'| {case} | {label} | [{a[0]:.2f}](runs/{f.name}) | [{b[0]:.2f}](runs/{g.name}) | {ms:.3f} | {tok} | {low} | {(a[4]+b[4])/2:.3f} | {a[-1]} |')
print('''
## 正确性与原有优化

- [编译内核对照](identity.log)显示原有 6,213 个入口全部一致，新加 `gguf_column_l_ordered` 和 `moe_expert_gguf_mma_m8_paired_gate_up`。原版的 MoE 多行直读、双行 lane pairing、HyperMix、INT8 稀疏注意力、Block Indexer、MMA 预填充、ANE Mixer 仍保留。
- [调度](selection.log)覆盖 23 种模拟设备及 8,533 组计划。列投影恢复上游归约顺序，保留本地 144 组与上游不同的选择记录。Apple9+ 调度摘要没有变化。
- [列投影](column-test.log)覆盖 55 种格式、220 组逐字节比较及回退路径。另有 [Qwen4 逐位测试](bitwise.log)、[着色器验证](qwen.log)和 [MoE 回归](moe.log)（Q4_K、Q6_K、IQ4_XS）。
''')
for m,text in [('chat','聊天'),('counting','计数'),('two','双行'),('draft','DFlash2')]:
 p=d/'runs'/f'combined-{m}.ids'
 if p.exists():
  ids=p.read_bytes()
  base=(d.parent/'pr166-fix/runs'/f'base-{m}.ids').read_bytes()
  print(f'- [{text}](runs/{p.name}) {len(ids.splitlines())} 个 token ID 和上游逐个对照，'+('全部一致。' if ids==base else '存在差异。'))
if not (d/'service.log').exists():exit()
print('''
## 本机命令服务对照

用原 `1.8.0-m2max` 和候选 `1.8.1-m2max`，按旧、新、新、旧顺序单独启动。只访问本机回环地址，使用本地权重、`--weights auto --verify-rows auto --max-context 8192 --max-cache-disk 0`。先预热，再分别请求 192 个 token。耗时不含进程启动，首 token 延迟与流式速度由 HTTP 客户端计时。输入长度、缓存命中、步数、输出摘要见[原始记录](service.log)。两个安装版本同时含上游升级和分支优化，差异不能单独归因给两个 PR。

| 场景 | 版本 | 输入 token | 总耗时 s | 首 token s | 解码 tok/s | 每步 GPU ms | 输出摘要 |
|---|---|---:|---:|---:|---:|---:|---|''')
records=[json.loads(line) for line in (d/'service.log').read_text().splitlines() if line.startswith('{')]
for i,label in [(1,'代码'),(2,'中等提示'),(3,'长提示')]:
 for key in ['old','new']:
  rows=[r for r in records if r['case']==i and r['label'].startswith(key+'-')]
  if not rows:continue
  def avg(k):return mean(r[k] for r in rows)
  print(f'| {label} | {key} | {avg("prompt"):.0f} | {avg("wall"):.3f} | {avg("ttft"):.3f} | {avg("decode_tps"):.2f} | {avg("decode_ms")/avg("steps"):.3f} | {", ".join(sorted(set(r["sha"] for r in rows)))} |')
for key in ['old','new']:
 rows=[r for r in records if r['case']!=0 and r['label'].startswith(key+'-')]
 if rows:print(f'\n{key} 共 {len(rows)} 个请求，平均总耗时 {mean(r["wall"] for r in rows):.3f} s。')
