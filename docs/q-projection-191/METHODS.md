# Q 投影合并的复测方法

## 三组改动

| 代号 | 基线 A | 实验 B | 每个适用分块的相关 GPU 调度次数 |
|---|---|---|---:|
| m | `m2max` · `bc2cf783`，ANE 仅门控 | [合并 Q 头](m2max-q.patch) | 180 → 30 |
| u | `apple7-m1-1.9.1` · `8f16763d`，原生 GPU | [合并同格式投影](upstream-qkv.patch) | SC117 为 30 → 10，OpenUncensored 为 30 → 16 |
| a | `8f16763d` 加 [仅用于基准的 Mixer 移植](upstream-gates-benchmark.patch) | 叠加与 m 相同的 [Q 头合并](m2max-q.patch) | 180 → 30 |

m、a 的 40 层中有 10 层做全注意力。每层按 16 头展开的查询和门控交错，每头 256 列，分别占 4 个 64 列块。原路径为 16 次 Q、1 次 K、1 次 V。新内核绑定整个 Q/gate 的权重平面，逻辑块 `y` 访问 `y + 4 × floor(y / 4)`，合成一次 Q 调度，保留原始列偏移。ANE 仍然只计算门控，K 和 V 沿用原计划。只处理支持的 Q4_K 或 Q8_0、无 K 分割、BF16 输出的 MMA 预填充。LoRA 更新、拆分、形状及格式不合要求时保留原路径。

u 的 Q 和门控原本已经由一次 GPU 投影完成。新内核同时读同格式的 K 和 V。SC117 十个目标注意力层的 Q、K、V 都是 Q8_0。OpenUncensored 十层的 Q 和 K 都是 Q4_K，其中四层 V 也是 Q4_K，六层的 V 为 Q6_K，仍单独计算。保留 gate 列，未开启 ANE。u 与 m 的改动覆盖不同计算，a 用来分离上游移植门控后同一优化的效果。

## 样本与指标

- 本机 Apple M2 Max，38 核 GPU。SC117 为 `Qwen4-35B-A3B-abliterated-UD-GGUF:UD-Q4_K_XL`，版本 `4506910f`，OpenUncensored 为 `Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M`，版本 `81a0b3d8`。共用 Qwen4-35B-A3B DFlash2 草稿 `c5a91526`。
- 基于 `dev/benchmarks/decode_profile.mm` 的原生整模型基准。单并发，权重 auto，INT8 KV，FP32 状态，BF16 激活，专家常驻，PLE 缓存 256 MiB。固定 8 行验证，每次冷请求预填充后继续 4 个解码周期。m 和 a 显式初始化 ANE Mixer，阈值 256 行。普通 decode-profile 没有这一步。
- 同一组内模型仅加载一次，每个请求重新创建状态。A、B 在同一进程、同一库切换。实测开关和计数器只编入测试文件，未进入候选补丁。首步全词表 FP32 logits 逐字节对照，首 token 及后续生成的 token ID 数组逐项对照，检查对应路径的执行层数、ANE 次数、未回退以及解码阶段未调用新路径。原始日志只保留输出摘要和少量计数。
- 主测 `chat` 与复测 `repeat` 使用内置英文重复段落，先做 6 个预热与回退请求。256、390、509、512、1024、2048、4096 tokens 各跑 ABBA，然后逆序 BAAB。每个模型每个方案有 28 对正式请求。4096 含两个整分块。128 行的预热校验短输入保持原路径。
- 第二种提示 `log` 由 [logprompt.py](tools/logprompt.py) 用 `serve1_messages(4096, 1)` 构造，日志保留到设定长度，尾部保留计数任务。512 tokens 有 8 对，2048 有 4 对。只测 m 与 u。脚本使用本地 Qwen4 的 tokenizer，无联网下载。
- 按实际运行顺序，首轮为 m-sc、u-open、a-sc、m-open、u-sc、a-open。复测先跑 u-open，随后是不同内容的日志对照 m-open、u-sc、m-sc、u-open，再复测 m-sc、a-open、u-sc、m-open、a-sc。所有整模型进程串行运行。
- `prefill_ms` 是冷请求原生预填充墙钟时间，含请求初始化和首个 token 选择。排除模型加载、HTTP、分词和后续解码。总吞吐为输入 token 总数除以总时间，变化率为 A 的时间和除以 B 的时间和再减 1。每两次相邻的同长度 A/B 请求配成一对，分别计算吞吐变化后取中位数。更快对数依据预填充墙钟时间。两套指标都保留所有正式样本。热状态的 0 表示 nominal，1 表示 fair。系统中其他任务的 GPU 占用未单独采集。
- 每种方案的 A/B 只验证同一计算模式下的等价性。纯 GPU 与 ANE 有不同的门控精度，不能跨模式要求输出相同。没有测试自动验证策略、HTTP 首 token 延迟、高并发、持久化缓存或故障注入。

## 从源码复现

在本归档分支的仓库根目录执行。需要本地有以上两个提交、`bc2cf783` 对应 `build/metal`、`build/host-step.metallib`、`build/engine/libsplash.a`，以及相同的开发环境与本地模型。两个模型路径应指向已有的含 `model.json`、`config.json`、`draft/`、`target/`、`tokenizer/` 的本地模型目录。

```bash
export SC_ROOT=/path/to/resolved-sc117
export OPEN_ROOT=/path/to/resolved-open
export T="$(mktemp -d /private/tmp/splash-q.XXXXXXXX)"
D="$PWD/docs/q-projection-191"
bash "$D/prepare.sh"
bash "$D/build.sh"
bash "$D/tools/memory.sh"
bash "$D/tools/build-logs.sh"
bash "$T/run.sh" m-sc u-open a-sc m-open u-sc a-open
SUFFIX=-repeat bash "$T/run.sh" u-open
bash "$D/tools/run-logs.sh" m-open u-sc m-sc u-open
SUFFIX=-repeat bash "$T/run.sh" m-sc a-open u-sc m-open a-sc
cp "$D/analyze.py" "$T/"
.venv/bin/python -B "$T/analyze.py" "$T"
```

`prepare.sh` 使用临时 Git 索引分别展开三个副本，`build.sh` 用相同编译选项构建并重用未改变的 Metal 对象。每个工具只比较同一份 metallib 内的原路径与候选路径。预先生成的结果位于 [results](results/)。从该目录重新汇总可在本报告目录执行 `python3 analyze.py`。移植补丁仅供隔离测试，未移植后续的缓存隔离修复，勿用于生产服务。

## 应用范围

- [m2max-q.patch](m2max-q.patch) 直接用于 `bc2cf783`。
- [upstream-qkv.patch](upstream-qkv.patch) 直接用于 `8f16763d` 的原生 GPU 路径。
- 复现 a 时先在 `8f16763d` 应用 [upstream-gates-benchmark.patch](upstream-gates-benchmark.patch)，再应用 [m2max-q.patch](m2max-q.patch)。不要叠加原生 GPU 补丁。
