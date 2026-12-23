from summarize import *
def gpu(group,model,mode):
 a,b,z=means(rows(group,model,mode),'med')
 return f'{a:.3f} | {b:.3f} | {z:+.2f}%'
def pct(g,m,k):
 return f"{means(rows(g,m,k),'med')[2]:+.2f}%"
def wall(g,m):
 return f"{means(rows(g,m,'auto'),'wall_ms_per_token')[2]:+.2f}%"
parts=['2026-12-23，38 核 Apple M2 Max，64 GiB，macOS 27.4。比较上游 apple7-m1-1.9.1（`8f16763d`）、仅加入精简单行改动的上游版（`5f62c76d`），以及 `m2max` 调整前（`2df0440d`）和调整后的版本。两组对照分开测量。','',
'只在 38 核 Apple8 上为单行解码配对。路由专家的 Gate 和 Up 均须为 Q4_K，共享专家的两个格式须相同且为 Q4_K 或 Q8_0。按每层实际权重判断。SC117 的 UD-Q4_K_XL 在 40 个目标层中命中 24 层，另 16 层的 Q5_K 与 Q8_0 组合沿用上游分割归约。OpenUncensored 的 Q4_K_M 命中 40 层。多行和预填充沿用上游的 MoE 调度与着色器。','',
'### 与上游的单行对照','','| 模型 | 上游 ms/步 | 加入单行配对 ms/步 | 耗时变化 |','|---|---:|---:|---:|']
for m in models:
 parts.append(f'| {models[m]} | {gpu("priced",m,"plain")} |')
parts+=['','### 与原 m2max 的固定行数对照','','| 模型 | 模式 | 改动前 ms/步 | 改动后 ms/步 | 耗时变化 |','|---|---|---:|---:|---:|']
for m in models:
 for k in ['plain','two','draft']:
  parts.append(f'| {models[m]} | {modes[k]} | {gpu("integration",m,k)} |')
parts+=['','每组按 ABBA 顺序串行运行，每次 96 个解码周期，取后 88 步 GPU 时间中位数，再对每版各轮取均值。上游单行及 m2max 的 SC117 单行加跑 BAAB。固定行数时同一模型、模式的输出摘要均一致。两行复制用于触发内核，不能据此推算正常的生成吞吐。','',
'自动调度单独预热单行管线，并按上游分组采集验证成本，避免跳过单行采样点。自动模式会按实测成本改变验证行数，出现不同输出，不能将每个 token 的耗时差直接归因于单行优化。','',
'复测使用 `build/engine-tests/decode-profile build/splash.metallib MODEL_ROOT`，两个模型共用 Qwen4-35B-A3B-DFlash2 草稿。固定参数为 `--prompt chat --prompt-tokens 2048 --cycles 96 --answer-tokens 2048 --widths 1 --kv-format int8 --weights auto --activations bf16 --state-format fp32 --expert-memory auto --ple-memory auto --attribute off --census on --census-cycles 8 --step-log on`。固定模式加 `--verify-rows all`，分别配 `--plain 1`、`--plain 2` 或 `--step-rows 8`。自动模式加 `--verify-rows auto --warmups on --warmup-widths 1`。']
(d/'result-note.md').write_text('\n'.join(parts)+'\n')
