from analyze import *
import shutil,zipfile
from pathlib import Path
out=d.parents[1]/'dist'/'sc117-decode-8f16763d'
out.mkdir(exist_ok=True)
branch=['','moe-single','moe-inplace','moe-paired','moe-combined','columns','decode-combined']
extra=[json.loads(x.read_text()) for x in sorted((d/'repeat').glob('*.json'))]
with (d/'samples.csv').open('w') as outcsv:
 w=csv.DictWriter(outcsv,['set']+list(records[0]));w.writeheader()
 for r in records:w.writerow(dict(r,set='main'))
 for folder in ['repeat','twocol']:
  for x in sorted((d/folder).glob('*.json')):
   r=json.loads(x.read_text())
   r['commit']=sha[r['variant']]
   r['rows']='/'.join(sorted(set(r['rows'])))
   r['thermal']='/'.join(r['thermal'])
   w.writerow({k:r.get(k,'') if k!='set' else folder for k in w.fieldnames})
shutil.copyfile(d/'samples.csv',out/'samples.csv')
text=[]
def emit(*a):text.extend(list(a))
emit('# Splash 1.9.1 · M2 Max 解码优化拆分实测','',
'2026-12-23　·　Apple M2 Max 38 核 GPU / 64 GiB　·　macOS 27.4　·　SC117/Qwen4-35B-A3B-abliterated-UD-GGUF，UD-Q4_K_XL','',
(d/'verdict.md').read_text(),'',
'## 实测版本','',
'各行以同一上游提交为基础。旧提交与 1.9.1 有冲突，按 m2max 的 2df0440d 适配。完整组合不含 ANE 混合器、稀疏注意力、预填充、提示查找等其他分支改动。','',
'| 测试组 | 本地分支 | 提交 | 内容 |','|---|---|---|---|')
desc=['已包含 PR #198','3f7ae6cc 的专用 gate/up，其他行沿用上游','ec0a7e02 的 1–8 行原地读取，保留 daff3adc 的 8 行上限','在原地读取上增加 46589146 的逐块 SIMD 配对及后续网格约束','在前一项上加入 2b851e15 的专用单行通道','ec0a7e02 剩余的单行列投影特化、HyperMix 和调度改动，保留上游 HyperLow 归约顺序','完整 MoE 与列投影一起启用']
for v,b,detail in zip(exp,branch,desc):
 name='codex/191-'+b if b else 'upstream/apple7-m1-1.9.1'
 emit(f'| {t[v]} | `{name}` | `{sha[v]}` | {detail} |')
emit('','[六份独立补丁](picks.zip) 均从 8f16763d 开始，分别应用到干净基线即可复现相应版本。不要叠加这些完整差异。','',
'## SC117 整步 GPU 时间','',
'每轮 96 步，取后 88 步的中位数。表中为正反两轮中位数的平均值，单位 ms/步。**负值表示耗时减少**。两行模式将同一 token 复制到两行以触发窄路径，不能当成两个有效生成 token。','',
'| 版本 | 单行 | 相对基线 | 两行 | 相对基线 | 8 行 DFlash2 | 相对基线 |','|---|---:|---:|---:|---:|---:|---:|')
for v in exp:
 row=[t[v]]
 for m in modes:
  row += [f'{mean(m,v):.3f}',f'{gain(m,v):+.2f}%' if v!='base' else '基准'] if stat(m,v) else (['见补测','—'] if v=='col' else ['未测','—'])
 emit('| '+' | '.join(row)+' |')
def abba_summary(folder):
 a=[json.loads(x.read_text()) for x in sorted((d/folder).glob('*.json'))]
 x=[r['med'] for r in a]
 b=(x[0]+x[3])/2;c=(x[1]+x[2])/2
 return f"四次中位数依次为 "+'、'.join(f'{v:.3f}' for v in x)+f' ms/步。上游均值 {b:.3f}，候选均值 {c:.3f}，相对变化 {(c/b-1)*100:+.2f}%。两组内最大相对波动为 {100*max(abs(x[0]-x[3])/b,abs(x[1]-x[2])/c):.2f}%。'
emit('','## 两组独立 ABBA 复测','','顺序均为上游、候选、候选、上游。两组单列，不与第一组混算。','','- 单行，完整组合。'+abba_summary('repeat'),'- 两行，仅列投影。'+abba_summary('twocol'),'')
emit('## 路径核对','',
'SC117 在 40 个目标层中有 24 层 Q4_K 和 16 层 Q5_K 路由专家 gate/up，所有共享专家 gate/up 都是 Q8_0。额外的第 41 组 GGUF 张量不计入这 40 层。专用单行内核要求路由与共享专家都在 Q4_K、Q6_K、IQ4_XS 范围内，因而均未命中。一般分块配对使用原有的 gate/up 内核名。8 行时调度规则不会为窄行配对扩大网格。','',
'下表为计时后捕获的 8 个周期中，各内核每周期的调度次数。独立回放计时不等于整步节省。','',
'| 模式 | 版本 | 收集输入 | 专用配对 | 普通 gate/up | HyperMix 列投影 | 两轮中位数 ms | 轮间差 |','|---|---|---:|---:|---:|---:|---:|---:|')
for m in modes:
 for v in exp:
  a=stat(m,v)
  if not a:continue
  times=' / '.join(f"{r['med']:.3f}" for r in a)
  emit(f"| {mnames[m]} | {t[v]} | {mean(m,v,'gather_n'):.0f} | {mean(m,v,'paired_n'):.0f} | {mean(m,v,'moe_n'):.0f} | {mean(m,v,'mix_n'):.0f} | {times} | {spread(m,v):.2f}% |")
emit('','## 独立 MoE 层验证','',
'以项目 gguf_moe_benchmark 的 35B 形状生成权重。每次提交 16 层，门控路由输入与权重固定。预热后在同一进程按 ABBA 顺序交替 40 组，A 关闭、B 开启指定选项。列出各自组内两次均值的中位数，单位为微秒/层。该表用于验证路径，与 SC117 的实测分开。','',
'| 路径 | 路由 gate/up、down、共享格式 | 行数 | 关闭 | 开启 | 变化 | B 专用派发数 |','|---|---|---:|---:|---:|---:|---:|')
for p in sorted(d.glob('check-*.log')):
 _,v,*fmts=p.stem.split('-')
 txt=p.read_text()
 for n in (1,2):
  data=[list(map(float,l.split()[3:])) for l in txt.splitlines() if l.startswith('timing '+str(n)+' ')]
  if not data:continue
  assert len(data)==40 and f'row={n} all 16 outputs match bitwise' in txt
  a=st.median((r[0]+r[3])/2 for r in data); b=st.median((r[1]+r[2])/2 for r in data)
  hits=re.search(f'row={n} variant=B paired=(\\d+)',txt)[1]
  emit(f"| {'专用单行' if v=='single' else '一般分块配对'} | {' / '.join(fmts)} | {n} | {a:.2f} | {b:.2f} | {(b/a-1)*100:+.2f}% | {hits} |")
emit('','## 复现条件','',
'使用项目 decode-profile 读取与前次服务测试相同的 SC117 4506910f 权重与 DFlash2 c5a91526 草稿，固定 2,048 token 的内置 chat 输入、单并发、INT8 KV、FP32 状态、BF16 激活和自动权重。单行与双行使用 --plain，8 行使用 --step-rows 8，故不会受自动行数选择影响。未计模型加载、预填充或 HTTP 开销。','',
'各模式分别正序再倒序，轮间差为两轮中位数之差的绝对值除以平均值。该测试不代表所有模型、上下文长度或正常服务的端到端速度。','',
'[原始数据 CSV](samples.csv) · [脚本、逐步记录与验证日志](records.zip)')
(out/'README.md').write_text('\n'.join(text)+'\n')
with zipfile.ZipFile(out/'picks.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted((d/'patches').glob('*.patch')):z.write(p,p.name)
with zipfile.ZipFile(out/'records.zip','w',zipfile.ZIP_DEFLATED) as z:
 for patt in ['*.py','*.commit','*.plans.log','*.test.log','*.sh','*.log','control.mm','control.txt','runs/*','repeat/*','twocol/*','verdict.md','samples.csv']:
  for p in sorted(d.glob(patt)):
   if str(p.relative_to(d)) not in z.namelist():z.write(p,p.relative_to(d))
