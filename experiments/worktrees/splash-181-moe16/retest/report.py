from pathlib import Path
import csv,statistics as st,math,re
p=Path(__file__).resolve().parent
data=list(csv.DictReader((p/'summary.csv').open()))
vs=['A','B','C']
def group(v):return sorted([d for d in data if d['variant']==v and d['rows']=='16'],key=lambda d:d['block'])
def vals(v,k):return [float(d[k]) for d in group(v)]
def mean(v,k):return st.mean(vals(v,k))
def diff(v,k='gpu'):return mean('C',k)-mean(v,k)
def effect(v):return diff(v)/mean(v,'gpu')*100
def interval(v):
    a=[c-b for b,c in zip(vals(v,'gpu'),vals('C','gpu'))]
    delta=st.mean(a)
    h=st.stdev(a)*2.571/math.sqrt(len(a))
    return f'{delta-h:+.2f} 至 {delta+h:+.2f}',sum(x<0 for x in a)
assert all(len(group(v))==6 for v in vs)
assert set(d['digest'] for d in data)=={'aa49e6a1a81d1bb1'}
assert set(d['tok'] for d in data)=={'2.48'}
assert len({re.search(r'^routed experts.*$',log.read_text(),re.M)[0] for log in (p/'runs').glob('16-[1-6]-?.log')})==1
def row(v):
    b=group(v)[0]
    return f"| {v} | {mean(v,'gpu'):.3f} | {min(vals(v,'gpu')):.2f}–{max(vals(v,'gpu')):.2f} | {mean(v,'steady'):.3f} | {mean(v,'wall'):.2f} | {b['dispatch']} | {b['gathers']} | {mean(v,'gather'):.3f} | {mean(v,'gate'):.3f} | {mean(v,'down'):.3f} |"
def logrow(i,s):
    link=lambda v:f"[{vals(v,'gpu')[i-1]:.2f}](runs/16-{i}-{v}.log)"
    return f"| {i} | {s} | {link('A')} | {link('B')} | {link('C')} | {vals('C','gpu')[i-1]-vals('B','gpu')[i-1]:+.2f} |"
orders='ABC CBA BCA ACB CAB BAC'.split()
def read_extra(v):
    s=(p/'runs'/f'16-check-{v}.log').read_text()
    assert 'aa49e6a1a81d1bb1' in s and '2.48 tokens per cycle' in s and '40 visits of 16 rows' in s
    assert ('moe_gather_rows' in s)==(v!='C')
    return float(re.search(r'median fused gpu ([0-9.]+)',s)[1])
extra={v:read_extra(v) for v in vs}
def sensitivity(v):
    r=vals(v,'gpu')[:5]+[extra[v]]
    return st.mean(r)
def srow(label,f):
    a,b,c=[f(v) for v in vs]
    return f'| {label} | {a:.3f} | {b:.3f} | {c:.3f} | {(c/b-1)*100:+.2f}% | {(c/a-1)*100:+.2f}% |'
def tail16(v):
    times=[]
    for i in range(1,7):
        s=(p/'runs'/f'16-{i}-{v}.log').read_text()
        ts=list(map(float,re.search('gpu ms in order: (.*)',s)[1].split()))
        times.append(st.median(ts[-16:]))
    return st.mean(times)
def slink(v):
    return f'[{v} {extra[v]:.2f} ms](runs/16-check-{v}.log)'
s=f"""# M2 Max 上的 16 行 MoE 独立复测

2026-12-14 · Apple M2 Max 38 核 · 64 GB · Splash 1.8.1

## 结果

{(p/'conclusion.txt').read_text().strip()}

| 比较 | 融合 GPU 时间差 (ms) | 相对变化 | 6 轮配对差的近似 95% 置信区间 (ms) | C 更快 |
|---|---:|---:|---:|---:|
| C − B，仅放宽上限 | {diff('B'):+.3f} | {effect('B'):+.2f}% | {interval('B')[0]} | {interval('B')[1]}/6 |
| C − A，含原地读取前置改动 | {diff('A'):+.3f} | {effect('A'):+.2f}% | {interval('A')[0]} | {interval('A')[1]}/6 |

负数表示 C 耗时更短。每个版本每轮取 decode-profile 报告的 48 个融合 GPU 周期中位数，汇总取 6 轮算术平均。区间用各轮配对差和 t 分布估计，样本量小，温度等系统变化可能造成相关性。去掉开头两个周期后单独取中位数作交叉检查。

| 版本 | GPU ms/周期 | 各轮范围 | 去前两周期 ms | 墙钟 ms/token | 调度数 | Gather 次数 | Gather ms | Gate/Up ms | Down ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(row(v) for v in vs)}

每个版本都强制执行 16 行验证步。B 和 C 的区别是允许原地读取的行数上限。算子耗时来自额外 8 个周期的独立回放，不能直接相加推算融合时间。18 次计时输出摘要均为 `aa49e6a1a81d1bb1`，每周期平均接受 2.48 个 token，回放日志里的专家路由分布相同。

## 每轮融合 GPU 耗时 (ms)

| 轮次 | 顺序 | A | B | C | C − B |
|---|---|---:|---:|---:|---:|
{chr(10).join(logrow(i,o) for i,o in enumerate(orders,1))}

## 第六轮波动与补测

原第六轮 C 的预填充用时 3,188.86 ms。前 29 个解码周期中多次超过 60 ms，最后 19 个周期均低于 45 ms。没有查明波动原因。上表保留原始六轮数据。按原第六轮顺序补跑整轮，得到 {'、'.join(slink(v) for v in 'BAC')}，输出摘要、接受率和调度变化一致。下表将完整替换第六轮与其他汇总方法并列，作为敏感性分析。补测是在看到异常后追加的。补测 B 的预填充升至 2,729.02 ms，A 的单个解码周期达到 7,251.86 ms，因此补测也存在明显干扰，不能据此认定加速。另对六轮每次运行的最后 16 个周期取中位数再求平均，以观察后段是否仍有差异。这是事后分析。

| 汇总方式 | A ms | B ms | C ms | C 相对 B | C 相对 A |
|---|---:|---:|---:|---:|---:|
{srow('原六轮平均',lambda v:mean(v,'gpu'))}
{srow('原六轮中位数',lambda v:st.median(vals(v,'gpu')))}
{srow('仅前五轮平均',lambda v:st.mean(vals(v,'gpu')[:5]))}
{srow('用整轮补测替换第六轮后平均',sensitivity)}
{srow('原六轮各取最后 16 周期中位数再平均',tail16)}

## 版本与复现

- A 为上游 `26030393`。
- B 为 `7302e0bf`，仅移植 `ec0a7e02` 中的 MoE 输入原地读取及必要的绑定和测试，最多 8 行。未加入 lane pairing。
- C 为 `d988c081`，从 `67d58c5a` 选择性 cherry-pick 上限调整和调度测试。排除了稀疏注意力、索引器和 Split-K。B、C 的 Metal 库用 cmp 验证相同，仍用 8 行 MMA tile。
- 模型为 Qwen4-35B-A3B-Uncensored Q4_K_M + DFlash2。单 lane，2048 token 提示，INT8 KV，BF16 激活，FP32 状态。脚本轮询相关测试进程，检测到重叠则保留该轮为 .overlap 文件并重跑。预跑不计入结果。
- [8 行调度](B/selection.log)、[16 行调度](C/selection.log)、[执行计划](C/plans.log)、[MoE 正确性](C/gguf-moe.log)、[补丁](moe16-181.mbox)、[CSV](summary.csv)、[复测脚本](run.py)、[统计脚本](stats.py)。

每个提交编译 `make -j8 build/splash.metallib build/engine-tests/decode-profile`，分别保存产物。进入任一组产物目录后用同一模型路径运行下列命令。

```sh
./decode-profile ./splash.metallib "$MODEL_ROOT" --widths 1 --kv-format int8 --prompt-tokens 2048 --cycles 48 --verify-rows all --attribute off --census on --census-cycles 8 --activations bf16 --step-log on --step-rows 16
```

正确性测试以 SPLASH_TEST_FORMATS=q4k,q6k,q20,iq4xs,nvfp4 运行 gguf-moe，10 组格式组合通过。两个实验版本均通过 23 个设备配置的 8,533 组调度检查和执行计划检查。实际 GPU 测量仅覆盖这台机器和固定提示的 16 行验证步。上次的 41.45 → 41.86 ms 来自两轮测试，旧实验版还包含其他 MoE 调整。早期启动校准的 7%–8% 降幅同时涉及多项代码变化，不能直接归给行数上限。单 lane 默认固定草稿块为 8 行，本次结果也不能直接用于预测服务吞吐。
"""
(p/'report.md').write_text(s)

