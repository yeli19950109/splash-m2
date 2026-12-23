from check import *
import contextlib
dest=root/'report.md'
def mean(v,k): return st.mean(values(v,k))
def med(v,k): return st.median(values(v,k))
with dest.open('w') as f,contextlib.redirect_stdout(f):
    print("""# M2 Max 单独复测 MoE 直读上限
2026-12-14 · Apple M2 Max 38 核 · 64 GB · Qwen4-35B-A3B-Uncensored Q4_K_M + DFlash2

**在 m2max 上恢复 Apple7/8 的 8 行原地读取上限。** 16 行直读在独立移植版上平均缩短 1.24%，在 m2max 上平均延长 0.35%，六轮仅两次更快。m2max 的墙钟耗时每 token 缩短 0.037 ms（0.21%），两版各胜三轮。两项差异的配对区间均包含零。去掉 40 次 gather 节省约 0.170 ms，同时 down 回放平均多用约 0.211 ms。回放无法给出融合时间的精确归因。

30 次正式运行合计 1,440 个周期，超过 60 ms 的 60 个周期恰好为每次的前两个。后续未见持续异常，无法据此确定上轮异常的原因。正式运行启动前未检测到其他受监测的推理任务，全部在首次尝试完成。

每次独立启动，固定单 lane、2,048 token 提示、INT8 KV、BF16 激活、FP32 状态。强制 16 行目标验证，每次 48 个融合周期，另做 8 个周期普查。单 lane 默认 all 通常为 8 行，不能把这里的时间差直接用于估算默认服务吞吐。

- A 为上游 1.8.1 `26030393`，B 为独立 8 行 `7302e0bf`，C 为独立 16 行 `d988c081`。沿用上次的三份构建产物。
- D 为 `m2max` 的 `2b851e15` 撤回 9–16 行直读，E 为原始 `2b851e15`。D 保留 1–8 行直读、#166、#167 和其他优化。[反向补丁](revert.patch)仅涉及校准和测试。两对 B/C、D/E 各自的 [Metal 库校验值](libraries.sha256) 相同。
- 每组各版本分别预热一次。正式测试先跑 ABC、CBA、BCA、ACB、CAB、BAC，再跑 DE、ED、ED、DE、DE、ED。顺序执行，启动前设备利用率达到 45% 时等待，期间轮询常见推理与测试进程。无法排除桌面渲染等其他占用。
- 主指标为每次 48 个周期的融合 GPU 耗时中位数。对六轮求均值、取中位数，并用同轮差值估算配对 t 区间。负值表示 16 行版更快。分项耗时来自独立回放。

| 版本 | 六轮均值 ms | 六轮中位数 ms | 去前两周期后均值 ms | 墙钟 ms/token | 调度数 | gather 次数 | gather ms | gate/up ms | down ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for v in sorted(data):
        print(f"| {v} | {mean(v,'gpu'):.3f} | {med(v,'gpu'):.3f} | {mean(v,'steady'):.3f} | {mean(v,'wall'):.3f} | {mean(v,'dispatch')} | {mean(v,'gathers')} | {mean(v,'gather'):.3f} | {mean(v,'gate'):.3f} | {mean(v,'down'):.3f} |")
    print("""
| 16 行版减对照 | 平均差 ms | 均值变化 | 中位数变化 | 16 行版更快 | 近似 95% 区间 ms | 去前两周期均值变化 |
|---|---:|---:|---:|---:|---:|---:|""")
    for a,b in ['BC','AC','DE']:
        if a not in data or b not in data: continue
        d,p,w,l,h=paired(a,b,'gpu')
        print(f"| {b} − {a} | {d:+.3f} | {p:+.2f}% | {(med(b,'gpu')/med(a,'gpu')-1)*100:+.2f}% | {w}/6 | [{l:+.3f}, {h:+.3f}] | {paired(a,b,'steady')[1]:+.2f}% |")
    print("""
## 各轮融合 GPU 耗时（ms）

| 轮次 | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|""")
    for i in range(1,7):
        print('|',i,'|',' | '.join(f"[{data[v][i]['gpu']:.2f}](runs/16-{i}-{v}.log)" if i in data.get(v,{}) else '—' for v in 'ABCDE'),'|')
    print('\n## 周期波动和输出核对\n')
    for group in ['ABC','DE']:
        rows=[r for v in group for r in data.get(v,{}).values()]
        if not rows: continue
        print(f"- {group} 在前两周期超过 60 ms 的有 {sum(r['early60'] for r in rows)}/{len(rows)*2}，后续超过 60 ms 的有 {sum(r['later60'] for r in rows)}/{len(rows)*46}，后续最高 {max(r['maxafter'] for r in rows):.2f} ms。")
    rows=[r for g in data.values() for r in g.values()]
    assert len({(r['digest'],r['tok'],r['routing']) for r in rows})==1
    print(f"- {len(rows)} 次正式测试的输出摘要均为 `{rows[0]['digest']}`，每周期平均产出 {rows[0]['tok']} token，普查的专家路由直方图完全一致。")
    print("""
[逐次 CSV](summary.csv) · [独立版日志](isolated.log) · [分支日志](branch.log) · [执行脚本](run.py) · [计算脚本](check.py)

```sh
./decode-profile ./splash.metallib "$MODEL_ROOT" --widths 1 --kv-format int8 --prompt-tokens 2048 --cycles 48 --verify-rows all --attribute off --census on --census-cycles 8 --activations bf16 --step-log on --step-rows 16
```
""")
