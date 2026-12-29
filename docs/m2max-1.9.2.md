# M2 Max 上的 Qwen4 长提示复测

> **注（2026-12-29）：** 本文记录的是含本地 FP16 ANE 门控实验版本的历史实测数据。由于 FP16 ANE 矩阵乘无法在数学上保证与 GPU FP32 累加逐位一致，在 8K/32K/128K 与 `--cached-states exact` 回放下均观察到相对纯 GPU 的输出分叉，本地 ANE 门控代码已归档至 `archive/m2max-ane-192-20261229`，当前 `m2max` 分支已移除 `AneMixer` 并回归纯 GPU 预填充（对应下表中的 C 组配置）。

**在 132,359 个输入 token 上，变基到 1.9.2-m1.1 后的预填充吞吐提高了 8.0%，首段文本提前了 7.34 秒。** 新旧版本都保留了本地 ANE 门控。下表的升级增幅按新版吞吐除以旧版吞吐再减一计算。

| 输入规模 | 实际 token 数 | A 旧版 tok/s | B 新版 tok/s | 升级增幅 | 首段文本用时，旧版 → 新版 |
|---|---:|---:|---:|---:|---:|
| 8K | 8,444 | 1,457.1 | 1,549.4 | +6.3% | 5.80 → 5.45 秒 |
| 32K | 33,172 | 1,408.5 | 1,501.7 | +6.6% | 23.55 → 22.09 秒 |
| 128K | 132,359 | 1,339.6 | 1,447.0 | +8.0% | 98.81 → 91.47 秒 |

128K 请求中，引擎记录的预填充时间从 98.61 秒降至 91.26 秒，减少 7.35 秒，与 HTTP 端观察到的 7.34 秒基本一致。9 个正式请求的前缀缓存命中数均为 0。各组同一长度的输入摘要一致，未记录到 ANE 重跑、Metal 或容量错误，采样时温控和内存压力均正常。

每个长度、每个配置只测了一次。新旧版在 32K 的输出摘要相同，8K 和 128K 的输出摘要不同。这组数据只衡量读取提示的速度，不据此判断回答质量或解码速度。

## 验证范围

GDN Metal 数值测试、运行时资源和内存压力测试通过。内核内存检查覆盖 65 个文件中的 4,678 个内核。完整 MoE 套件在着色器验证下跳过了部分无法编译的内核，本次中止了该套件。单独运行的单行 MoE 配对和回退用例通过，未开启着色器验证。

协议、分词、原生后端和服务启动相关的 200 项 Python 测试通过。另测多轮回复缓存时，本机微调模型在工具调用或思考结束标记前有空白符差异，出现 5 个断言失败。用相同分词器和未修改的 `1.9.2-m1.1` 复现了相同的失败。本次基准仅使用单轮文本请求。

## GPU 节省的时间

在同一台机器上用 [`decode-profile`](../dev/benchmarks/decode_profile.mm) 另测 4,080 个内置聊天 token。新旧版本都直接运行 GPU 路径，不启用 Mixer，按旧、新、新、旧的顺序各测两次。正常执行整段预填充的平均 GPU 时间从 2,851.66 ms 降至 2,684.64 ms，减少 5.9%。下表用单独重放各次派发的计时，便于定位开销，详见[内核记录](m2max-1.9.2-gpu.csv)。

| 内核分组 | 旧版 ms | 新版 ms | 耗时变化 |
|---|---:|---:|---:|
| GDN 预填充（含扫描） | 173.28 | 111.32 | −35.8% |
| 其中的分块扫描 | 116.81 | 88.97 | −23.8% |
| 稀疏注意力及归约 | 208.99 | 181.16 | −13.3% |
| MoE 专家投影 | 919.46 | 887.05 | −3.5% |
| GGUF 预填充投影 | 1,317.99 | 1,292.36 | −1.9% |

- **GDN**。旧版准备和求解各派发 60 次。新版[在准备阶段完成求解](../runtime/metal/kernels/common/gdn_solve.h)，共 60 次。[Apple7/8 的扫描优化](https://github.com/paperniuk/splash/pull/206)按读取顺序存放 K、Q，将分散的 8 次 2 字节加载合并为一次 16 字节加载，并提前读入下一步。仅扫描一项在旧版只占整段重放时间的 4.1%。
- **稀疏注意力**。[Apple7/8 的内核](../runtime/metal/kernels/common/sparse_attention_sgf.h)调整了 INT8 KV 的读取和暂存布局。K 的每行补 16 字节，减少多个线程读同一存储体的冲突。这里的 INT8 指 KV 缓存，两版 GPU 激活都是 BF16。
- **最后一层**。新版[只为需要输出的行安排部分计算](../runtime/model/QwenTarget.cpp)。这次输入分两块，MoE 的 32 行 gate/up 内核从 80 次变为 78 次，另有两次小规模计算。旧版和新版整段重放分别有 2,305 和 2,228 次派发。

重放和 HTTP 测试的输入、长度、执行方式都不同，不能把这里的比例直接分摊到 128K。复测参数为 `--prompt-tokens 4080 --cycles 1 --widths 1 --kv-format int8 --state-format fp32 --weights original --activations bf16 --verify-rows all --attribute on`。表中各组分别匹配 `prefill_gdn_`、`prefill_gdn_scan_blocks`、`sparse`、`moe_expert`、`gguf_prefill`，扫描已包含在 GDN 合计里。

## 两种 ANE 路径

上游 [`AneFfn`](../runtime/ops/AneFfn.hpp) 按中间通道拆分稠密 FFN，GPU 和 ANE 各算一部分，ANE 使用 8 位权重和 8 位激活。[`6ef04b84`](https://github.com/paperniuk/splash/commit/6ef04b849799ce49f9a81f8bc51bf5c78962d055) 修复了手动指定 `--ane-ffn-share` 后只预热部分层导致的启动失败。Qwen4-35B-A3B 的 FFN 是稀疏 MoE，无法使用这条路径。

本地 [`AneMixer`](../runtime/ops/AneMixer.hpp) 在单个分块至少 256 行时，把 GDN 的 z 投影或注意力输出门投影交给 ANE，用 FP16 计算。GPU 同时处理其他投影，等到要用门值时再同步。FP16 权重和缓冲区约占 664 MiB。稠密 FFN 已经拆分或还在等待校准时，[启动逻辑](../runtime/engine/RuntimeResources.mm)不会再启用 Mixer。

两者共用 `/status` 的 `ane_ffn` 字段。确认具体路径要看 `reason` 和 `evaluations`。C 显示 FFN 并非全部稠密，调用次数为 0。B 的 128K 请求有 65 个分块使用 ANE，每块 39 次，共 2,535 次。最后一层只需要少量输出行，[Qwen4 的执行逻辑](../runtime/model/Qwen4ExpTarget.cpp)在这种情况下将门控留给 GPU。旧版 A 同一请求用了 2,600 次 ANE。

| 输入 | C 关闭门控 tok/s | B 开启门控 tok/s | B 相对 C | 节省时间 |
|---|---:|---:|---:|---:|
| 8K | 1,399.8 | 1,549.4 | +10.7% | 0.58 秒 |
| 32K | 1,384.6 | 1,501.7 | +8.5% | 1.87 秒 |
| 128K | 1,330.0 | 1,447.0 | +8.8% | 8.05 秒 |

新版 128K 关闭门控用时 99.52 秒，开启门控用时 91.47 秒。这组比较只切换同一份新版程序的门控开关。升级对照的 A 和 B 都开着门控，两个增幅不能相加。

## 官方的 43% 怎么来的

[官方测试](https://github.com/incoai/splash/blob/1.9.2/docs/performance.md#splash-192)使用 32 核 GPU、36 GB 的 M5 Max 和 Unsloth Qwen4-35B-A3B UD-Q4_K_M。1.9.1 到 1.9.2 的 128K 吞吐从 5,035 提升至 7,219 tok/s，增长 43.4%，同等输入所需时间减少 30.3%。8K 从 5,267 到 7,500 tok/s，也提高了 42.4%。

- **矩阵计算**。M5 的 GPU 矩阵单元执行 INT8 乘法的速率约为 BF16 的两倍。新版默认的 `--activations auto` 覆盖更多 GGUF 投影和符合条件的 MoE gate/up，输入行量化一次可供多个专家共用，部分 down 投影保留 BF16。官方在 [8K 和 33K 的对照](https://github.com/incoai/splash/blob/1.9.2/docs/server.md#activation-precision)中测得 `auto` 比 `bf16` 省时约 19%。
- **专家权重驻留**。按 1M 上下文上限规划时，旧版在 36 GB 机器上可能装不下全部专家。新版可以[借用长请求和视觉编码器暂未使用的内存](https://github.com/incoai/splash/blob/1.9.2/docs/release-notes/1.9.2.md#speed)。长提示的一个分块通常就会用到一层中几乎所有专家，增加驻留可减少反复从 SSD 读入和重排的开销。
- **稀疏注意力**。[QSA](https://github.com/incoai/splash/blob/1.9.2/docs/internals.md#sparse-attention) 仍然每行选择 512 个历史块，每块 4 个 token。长序列可先用 INT8 筛选，再用 BF16 重算临界候选。符合条件时由两行共享块列表，减少四行合并时多读的无关块。

没有同一台 M5 Max 的 128K 逐项消融数据，无法把 43.4% 精确分配给各项。M2 Max 的 [Apple8 GPU 路径](../runtime/ops/KernelCalibration.hpp) 不使用上述 M5 专用的 INT8 投影和索引内核，本次三个配置也都能容纳全部专家。

## 测试条件

2026-12-28，38 核 GPU 的 Apple M2 Max，64 GiB 统一内存，macOS 27.4，接通电源。只统计独立复测这一轮的请求，排除先前受其他工作干扰的轮次。测试期间没有同时编译、执行回归测试或运行另一个推理服务。

| 组别 | 代码 | ANE 门控 |
|---|---|---|
| A | 原 `m2max` 的 `b03d91b5`，基于 `1.9.1-m1.1` | 默认开启 |
| B | 将 A 的 7 个提交变基到 [`1.9.2-m1.1`](https://github.com/paperniuk/splash/releases/tag/1.9.2-m1.1)（`2b01cc82`），得到 `9ef64fe6` | 默认开启 |
| C | 与 B 完全相同的程序，设置 `SPLASH_ANE_MIXER=0` | 关闭 |

- 本机 Qwen4-35B-A3B-Uncensored Q4_K_M 微调版，搭配 incoai DFlash2。两个版本各用配套的 Python 服务和原生程序。新版保留上游的工具调用边界和本地的代码查找，使用协议 v22。
- 顺序为 A、B、C，每组单独启动服务，先预热 1,184 个 token，再依次请求 8K、32K 和 128K。每种配置、每个长度各测一次。固定贪心解码、关闭思考、seed 42、输出上限 32 个 token。只看读入提示的性能。
- 本机 HTTP 流式请求，TTFT 从发出请求算到收到首段文本。吞吐 = 未命中的输入 token 数 ÷ TTFT。采用 [`speed.py`](../dev/benchmarks/speed.py) 的重复编程题和计时器，每个长度的前缀固定。标称长度按字符数估算，实际 token 数以服务端统计为准。
- 参数为 `--max-context 147456 --max-cache-disk 0 --max-concurrent-requests 1 --activations bf16 --kv-format int8 --state-format fp32 --verify-rows auto`。KV 留在内存，路由专家 18,641 MiB 全驻留。PLE 表仍然按需从 SSD 读取，行缓存可在同一进程内复用。缓存命中为零指没有复用先前的提示前缀。
- [逐请求数据](m2max-1.9.2.csv)包括预热。计时器和 ANE 计数取请求前后的差值。`input_sha256_16` 与 `output_sha256_16` 分别为用户消息和生成文本的 SHA-256 前 16 位。ANE 和 GPU 工作可以重叠，不能把它们的累计时间相加当成请求时间。

在各自新启动的服务上，从新版仓库根目录运行以下客户端即可复现单轮请求。将端口改为本地监听端口。

```python
import json
from types import SimpleNamespace
from dev.benchmarks import speed

url = "http://127.0.0.1:8000/v1"
model = speed.first_model(url, None)
prompts = [item["text"] for item in json.loads(speed.PROMPTS.read_text())["prompts"]]
args = SimpleNamespace(temperature=0, top_p=None, thinking="off", extra_body={"seed": 42})
for n in (1024, 8192, 32768, 131072):
    text = speed.tag(f"{n:016x}") + speed.long_prompt(prompts, n)
    body = speed.request_body(model, text, 32, args)
    row = speed.measure(speed.stream(url, None, body, 650))
    assert row["cached_tokens"] == 0
    print(row["prompt_tokens"], row["ttft_s"], row["prefill_tps"], row["output_sha256"])
```

## 后续修正与生成对照

上面的性能数据保留了当时的门控策略。后续复测发现，固定 `--verify-rows all` 后，开启 ANE 门控时，8K 的首个 token 和 32K 的第 25 个 token 仍与纯 GPU 不同。

[门控调度](../runtime/model/QwenTarget.hpp)现在按模型的索引预算判断何时开始使用 ANE。Qwen4-35B-A3B 的预算是 512 个块，每块 4 个 token。只要有一条序列尚未处理完前 2,048 个 token，整个分块的门控就留在 GPU。缓存恢复后按已处理的位置判断。没有块索引的模型沿用原规则。

复测时，把上面 `speed.request_body` 的输出上限从 32 改为 128，循环只保留 `(1024, 8192, 32768)`。固定 `--verify-rows all`，分别以 `SPLASH_ANE_MIXER=0` 和 `1` 启动服务，每次启动后运行一次客户端，对比最后一列。两组请求均未命中前缀缓存。

| 输入 token | 修正后 ANE 调用 | 两条路径的输出 SHA-256 前 16 位 |
|---:|---:|---|
| 8,444 | 117 | `72f0e0293f62057f` |
| 33,172 | 624 | `d772c4906ea34e9a` |

两组生成文本均逐字节一致。后续分块仍会引入 FP16 舍入，其他提示、更长输出和[缓存恢复](server.md#state-precision)仍可能产生差异。
