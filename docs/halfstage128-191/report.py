from pathlib import Path
import csv
from statistics import median
folder=Path(__file__).resolve().parent
def read(name):
    with (folder/'results'/name).open() as f:
        return list(csv.DictReader(f))
data=read("summary.csv")
assert len(data)==128
def phase(fn,kind):
    rows=[r for r in data if r['test']==fn and r['kind']==kind]
    def total(key):return sum(float(r[key]) for r in rows)
    return f"{(total('trial_ms')/total('base_ms')-1):+.2%}" if rows else "—"
single='\n'.join(f"| {label} | {phase(fn,'prefill')} | {phase(fn,'verify')} |" for label,fn in [
    ('仅 K，复用暂存区','k-reverse'),('K/V 都展开，复用暂存区','kv-reverse'),
    ('K/V 都展开，错开相邻槽的 K 加载顺序','kv-swap-reverse'),('仅 K，K 与 V 独立存放','separate'),
    ('错开 K 加载顺序，含 QSA 索引器','swap-index')])
model=[]
for f in ('model.csv','long.csv'):
    rows=[r for r in read(f) if r['warmup']=='0']
    cases=[rows[i:i+2] for i in range(0,len(rows),2)]
    assert all(sorted(x['variant'] for x in case)==['A','B'] for case in cases)
    for ph in ['prefill','decode']:
        col=ph+'_ms'
        a,b=[[float(r[col]) for r in rows if r['variant']==v] for v in 'AB']
        speeds=[x/y-1 for x,y in zip(a,b)]
        model.append(f"| {rows[0]['input']} | {ph} | {len(cases)} | {median(a):,.2f} | {median(b):,.2f} | {median(speeds):+.2%} | {sum(z>0 for z in speeds)}/{len(cases)} |")
text="""# M2 Max 上的 G8 INT8 KV 128 线程 HalfStage

**建议保留上游实现。** 在本次整模型测试中没有看到稳定的加速。以 FP16 暂存 K/V 保留了测试输出的位模式，但验证阶段的单层耗时上升。

2026-12-23，Apple M2 Max，独立工作树基于 paperniuk/splash 的 `apple7-m1-1.9.1` 提交 `8f16763dc3132197ef78996775fc096e8059a009`。没有叠加 m2max 或末层裁剪改动。

## 真实模型

SC117 Qwen4-35B-A3B UD-Q4_K_XL，DFlash2，单请求，INT8 KV、FP32 状态、BF16 激活、专家常驻、PLE 256M。decode-profile 内置聊天提示，固定每步 8 行、32 个解码周期。A 为上游，B 为 [K/V 交错加载版](kv-swap/variant.patch)。同进程交替，两个内核在同一 Metal 库中，通过测试程序切换。比较原生墙钟时间，不含分词、HTTP 和加载模型。

| 输入 | 阶段 | 对照组 | A 中位耗时 ms | B 中位耗时 ms | 配对吞吐变化中位数 | B 更快 |
|---:|---|---:|---:|---:|---:|---:|
"""+'\n'.join(model)+"""

吞吐变化按每对 A 耗时除以 B 耗时再减 1，正数更快。各列独立取中位数。[4K 记录](results/model.csv) 剔除一对预热，首个正式对照组出现明显跳变，单组预填充吞吐变化 +20.51%，其余五组均小幅变慢。所有正式组按总时间计算的 +3.31% 由首组主导。[8K 复测](results/long.csv) 增加到两对预热。样本量小，不能把零点几百分点视为确定收益。

每轮直接比较首 token 的全词表 FP32 logits 字节和随后 32 个周期的 token ID 序列，同一输入下全部一致。4K 和 8K 每轮分别校验了 79 和 83 个后续 token。没有逐层比较模型所有内部张量。

## 单层注意力

`attention-sweep --shapes q4 --kv-format int8`，16 个查询头，2 个 KV 头，维度 256。每组保留 4 行、128 线程，Query 读取、列表、split 和缩放顺序沿用上游。K/V 版各线程读取同一槽的 4 个 token × 16 维，先把 INT8 K 精确展开到 FP16，再复用同一片线程组内存展开 V。FP32 缩放系数仍在原位置参与计算。独立存放版只展开 K，保留 INT8 V，增加 8 KiB 暂存空间来省去一次同步。

下面是**耗时变化，负数更快**。历史为 2K、8K、32K、128K，Prefill 另加 2048 行，Verify 用 1 条序列各测 8 行和 16 行。按四个或八个场景的融合 GPU 时间中位数加总，除以相应的原版总时间。前四行使用重叠的合成稀疏块列表，每例每版交错 24 次。最后一行含实际 QSA 索引器，每例 20 次。单层结果不能直接换算成模型吞吐。

| 方案 | Prefill | Verify |
|---|---:|---:|
"""+single+"""

[全部 128 对结果](results/summary.csv)包括初筛、反向复测、索引器和分散位置读取，共 52 种不同输入配置。每对预热后先比较实际输出的每个字节，全部通过。文件中以 `-reverse` 结尾的是先加载候选库的复测，CSV 始终以原版为 base。初筛还包含 1 行、4 条序列的场景。不同版本使用相同的编译选项，单层库只链接测试所需的代码。

## 正确性检查

四个候选均通过 [针对 G8 的专项测试](focused.mm)，覆盖 FP64 参考输出、尾块、多序列、Table16 门控、读取分散的 KV 块及分段预填充。较大的 `paged-attention-plan` 首次运行在交错版的解码门控用例停下，因精简测试库缺少 `decode_linear_gguf_prepare`。补回该函数后，改用专项入口执行门控与后续检查，未从头重跑整个套件。原始报错及补测日志分别见 [首次运行](results/kv-swap-plan.log) 和 [补测](results/kv-swap-focused.log)。

## 复查

在本目录运行 `python3 stats.py k kv kv-swap-reverse kv-reverse k-reverse separate swap-index swap-located`、`python3 model_stats.py`、`python3 long_stats.py` 即可从原始日志复算。四个目录中的 variant.patch 都基于同一原版，独立应用。用干净的上游检出作为本目录的 src，在副本中运行 `bash reproduce.sh` 可重新构建并覆盖该副本的数据。真实模型测试还需提供本地模型根目录环境变量 `MODEL_ROOT`。
"""
(folder/'README.md').write_text(text)
