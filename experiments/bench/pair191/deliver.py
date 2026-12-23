from summarize import *
from checks import validate
import subprocess,hashlib
validate()
out=d.parents[1]/'dist'/'moe-q4k-191'
out.mkdir(exist_ok=True)
def mark(x):
 return '%.3f → %.3f (%+.2f%%)'%(x[0],x[1],x[2])
def allcells(g,m,kind,field):
 rs=rows(g,m,kind)
 return mark(means(rs,field)) if rs else '—'
def write_set(path,items):
 with path.open('w') as f:
  w=csv.DictWriter(f, list(items[0]));w.writeheader();w.writerows(items)
write_set(out/'samples.csv',data)
info=[]
for (group,model,mode,num),s,rs in sets():
 info.append(dict(group=group,model=model,mode=mode,number=num,base=s['baseline'],candidate=s['candidate'],change=s['regression'],noise=s['noise'],bound=s['bound'],verdict=s['verdict'],same_digest=len(set(r['sha'] for r in rs))==1,wall_change=means(rs,'wall_ms_per_token')[2]/100))
write_set(out/'groups.csv',info)
log=[]
def emit(*a):log.extend(a)
emit('# 38 核 M2 Max · MoE 单行解码与多行回退','',
'2026-12-23　·　Splash 1.9.1　·　macOS 27.4，64 GiB 统一内存','')
if (d/'conclusion.md').exists():emit((d/'conclusion.md').read_text(),'')
gname={'runs':'上游与初版（含通用配对）','narrowed':'上游与仅 Q4_K + Q8_0 的对照','integration':'原 m2max 与精简候选','priced':'上游与精简候选'}
for group in ['integration','priced','narrowed','runs']:
 emit('## '+gname[group],'','| 模型 | 模式 | GPU ms/步，基线 → 候选 | 实测 ms/token，基线 → 候选 | 输出摘要 |','|---|---|---:|---:|---|')
 for model in models:
  for mode in modes:
   rs=rows(group,model,mode)
   if not rs:continue
   emit(f"| {models[model]} | {modes[mode]} | {allcells(group,model,mode,'med')} | {allcells(group,model,mode,'wall_ms_per_token')} | {'一致' if len(set(r['sha'] for r in rs))==1 else '有差异'} |")
 emit('')
emit('## 每组波动与路径核对','','每组四次，负值表示耗时减少。以下时间按 A、B、B、A 列示。反向复测按版本重排，原顺序见 CSV。末列为计时后捕获的 8 个周期内每步平均的专用内核调用数。自动模式的实际步宽由每轮校准和生成历史决定，摘要不一致时每 token 耗时只描述该轮表现。','','| 对照 | 模型 | 模式 | 组 | 4 次 GPU 中位数 ms | 耗时变化 | 轮间差 | 专用派发 A → B |','|---|---|---|---|---|---:|---:|---:|')
for (g,m,k,i),s,rs in sets():
 x=' / '.join(f"{r['med']:.3f}" for r in rs)
 hits=[st.mean(r['pair'] for r in rs if r['side']==v) for v in 'AB']
 emit(f"| {gname[g]} | {models[m]} | {modes[k]} | {i+1} | {x} | {s['regression']:+.2%} | {s['noise']:.2%} | {hits[0]:g} → {hits[1]:g} |")
emit('','## 运行条件','',
'本机 SC117/Qwen4-35B-A3B-abliterated-UD-GGUF，UD-Q4_K_XL，及 OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF，Q4_K_M。两者使用同一个 DFlash2 草稿。SC117 的 40 层中 24 层是 Q4_K 路由加 Q8_0 共享，另 16 层是 Q5_K 加 Q8_0。OpenUncensored 的 40 层均为 Q4_K 路由加 Q4_K 共享。','',
'decode-profile，单并发，内置 chat 输入 2,048 token，权重 auto，KV INT8，BF16 激活，FP32 状态。每轮 96 个解码周期，GPU 时间取去掉前 8 步后的中位数。墙钟每 token 耗时使用工具报告的完整 96 步数据。单行及两行使用 --plain 1 和 --plain 2，后者复制同一输入以触发两行内核。固定 8 行采用 --step-rows 8。自动调度启用预热并测量单并发的验证成本。所有数据均排除模型加载、预填充和 HTTP 开销。','',
'按项目 dev/benchmarks/abba.py 计算每组轮间差，即各版本两次差值绝对值除以均值后取较大值。超过 5% 的组不能单独支持结论。未超过回归阈值并不证明有收益。','',
'实验标签 runs、narrowed、priced、integration 分别表示初版、混合格式对照、精简上游候选及 m2max 集成候选。样本所在文件夹、组号、轮次与提交见配套文件。','',
'[原始 CSV](samples.csv) · [逐组指标](groups.csv) · [验证日志和脚本](records.zip)')
(out/'README.md').write_text('\n'.join(log)+'\n')
with zipfile.ZipFile(out/'records.zip','w',zipfile.ZIP_DEFLATED) as z:
 for pat in ['*.log','bench.py','models.py','report.py','compare_more.py','checks.py','summarize.py','deliver.py','*.sh','*.md','versions.json',*[g+'/*' for g in labels]]:
  for p in sorted(d.glob(pat)):
   if p.is_file():z.write(p,p.relative_to(d))
print(out)
