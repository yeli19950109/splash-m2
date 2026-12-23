# Apple M2 Max 真实模型基准测试与第 0–4 项移植对比

初测 2026-12-11 · 复测 2026-12-14、2026-12-23 · Apple M2 Max (38-core Apple8 GPU, 12-core CPU, 64 GiB 统一内存) · Qwen4-35B-A3B · Splash `m2max`

**1.9.1 的 MoE 仅在特定单行解码中配对，多行沿用上游，详见[第 9 节](#9-moe-单行配对复测)。** [第 7 节](#7-单独复测-moe-原地读取上限)列出固定 16 行的交叉复测，[第 8 节](#8-列投影修复与单行解码)记录 #166 的输出修复与 #167 的单行测试。

第 1–6 节保留 12 月 11 日的[移植实验](./m2-max-porting-analysis.md)。下文 `m2max_new` 特指 `67d58c5a`。当时的服务级测试采用 A–B–C–C–B–A 六轮对称交叉顺序，串行执行以减小热态与频率漂移。

---

## 1. 测试配置与对比版本

### 硬件与服务参数

- **硬件**：Apple M2 Max（Apple8 GPU 38 核，CPU 12 核，统一内存 64 GiB，热态全程 `nominal`）
- **目标模型**：`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M`（专家常驻 18,641 MiB，PLE 流式读取 + 233 MiB 行缓存）
- **草稿模型**：`Qwen4-35B-A3B-DFlash2`（BF16，每 lane 草稿块 8 行，目标验证上限 16 行）
- **公共运行参数**：`--kv-format int8 --weights auto --max-cache-disk 0 --offline --language-only`（16-bit 投影在 `--weights auto` 下运行为 `Q8_0`，激活保持 `bf16`）
- **请求参数**：`temperature=0.0`、`seed=42`、`reasoning_effort="low"`，每次请求使用唯一前缀避免跨请求 KV 缓存命中干扰

### 对比的三个版本

| 标识 | 版本 / 提交 | 核心特征 |
|---|---|---|
| `splash-m1` | `1.8.0-m1` (`e9a0d815`) | 上游 Apple7/8 支持基线（纯 Metal 预填充与解码，`moe.narrowRows = 0`） |
| `m2max_prev` | `m2max` (`1a0a4528`) | 合入列投影 / Hyper-Connection 优化、MoE 8 行直读（`ec0a7e02`）及默认 FP16 ANE gates-only Mixer 预填充卸载 |
| `m2max_new` | `m2max` (`67d58c5a`) | 在 `1a0a4528` 基础上合入经硬件归因筛选的 **第 1–4 项** 内核与调度优化 |

---

## 2. 第 0–4 项落地与硬件归因筛选结论

| 项目 | 内容 | 处置 | 38 核 M2 Max 实测归因结论 |
|---|---|---|---|
| **Item 0** | `decode-profile --census on --experts on` 基线普查 | **完成** | `attention_q8_sparse_sgf_kv2_g8_vt` 在 2K 即排全模型解码耗时第 3（`1.58–1.59 ms`），16K 升至 `2.16 ms`；DFlash2 每层命中 `18–31` 个去重专家，`10-16 rows` 步耗时达 `42.66 ms` |
| **Item 1** | Sparse Attention INT8 KV + Query 共享内存暂存 | **保留** | [paged_attention_sgf.h](../runtime/metal/kernels/common/paged_attention_sgf.h) 改为 4 字节对齐 `uint` 读取消除 `kValStride = 36` 非对齐访问；[sparse_attention_sgf.h](../runtime/metal/kernels/common/sparse_attention_sgf.h) 与 [sparse_attention.metal](../runtime/metal/kernels/shared/sparse_attention.metal) 为 `int8_t` 开启 `kStagedQueryBlocks = 1` 与 `StageKeys = true`，每 32-token 步省 1 次屏障。解码该内核耗时下降 **`-18.5%` ~ `-19.9%`**（2K: `1.594 → 1.277 ms`，16K: `2.162 → 1.738 ms`），4K 预填充下降 **`-11.4%`**（`373.63 → 331.16 ms`） |
| **Item 2** | Block Indexer XOR Swizzle + 零桶 SIMD 归约 | **保留精简版** | [block_indexer.metal](../runtime/metal/kernels/shared/block_indexer.metal) 在 Apple7/8 寄存器路径加入 `c ^ (row & 7)` 消除 bank 冲突，并在 `indexer_select_row` 首轮对 `bin == 0u` 做 `simd_sum` 归约（剔除 1024 线程下引发动态索引栈溢出的局部数组缓存）。16K 下 `block_indexer_score_tree_sgf` 下降 **`-19.5%`**（`0.174 → 0.140 ms`） |
| **Item 3** | MMA Prefill 128 线程 Split-K Staging | **保留 `SplitStage`，剔除两项退化子改动** | [gguf_mma_tile.h](../runtime/metal/kernels/common/gguf_mma_tile.h) 保留 `stage_half_group` 与 `PrefillStageLoader<F, true>`（Split-K 预填充由 128 线程分担解码，减半寄存器占用）。**剔除** PR #144 的 `kStride = kStep + 4`（18 word 步长导致 `18*7 + 2 = 128 ≡ 0 (mod 32)` 二路 bank 冲突，4K 预填充退化 `+105 ms`）与 `kMmaNarrowNPrefillTiers`（`N=256` 取消 Split-K 后 `grid=128` 在 38 核 GPU 上产生 `128/38 = 3.37` 尾波闲置，退化 `+37.6 ms`） |
| **Item 4** | Apple7/8 `moe.narrowRows` 从 8 放宽至 16 | **12 月 14 日撤回** | 早期 16 行启动校准从 `42.52 ms`（`m2max_prev`）和 `42.02 ms`（`splash-m1`）降至 `38.15–40.30 ms`（中位 `38.92 ms`）。这 7.4%–8.5% 的降幅包含多项改动。[单独复测](#7-单独复测-moe-原地读取上限)未在 `m2max` 上复现稳定收益。 |

---

## 3. 预填充吞吐对比（A–B–C–C–B–A，6 轮对称交叉）

各上下文档位统计引擎预填充吞吐（`prefill_input_tokens / prefill_wall_ms`），`512`–`8192` 每轮重复 2 次（每版本 4 个样本），`16384` 每轮 1 次（每版本 2 个样本）：

| 目标档位 (实际 Token 数) | `splash-m1` 中位 (耗时) | `m2max_prev` 中位 (耗时) | `m2max_new` 中位 (耗时) | `m2max_new` 均值 | vs `splash-m1` | vs `m2max_prev` |
|---|---:|---:|---:|---:|---:|---:|
| `~512` (`n = 473`) | `1043.0 tok/s` (`453.8 ms`) | `1135.4 tok/s` (`416.6 ms`) | **`1135.1 tok/s`** (`416.7 ms`) | `1123.8 tok/s` | **`+8.83%`** | `-0.03%` |
| `~1024` (`n = 950`) | `1175.0 tok/s` (`808.9 ms`) | `1295.4 tok/s` (`733.4 ms`) | **`1278.6 tok/s`** (`743.3 ms`) | `1279.9 tok/s` | **`+8.82%`** | `-1.29%` |
| `~2048` (`n = 1904`) | `1237.9 tok/s` (`1538.2 ms`) | `1336.3 tok/s` (`1425.1 ms`) | **`1357.9 tok/s`** (`1402.4 ms`) | `1358.2 tok/s` | **`+9.69%`** | **`+1.62%`** |
| `~4096` (`n = 3817`) | `1181.0 tok/s` (`3232.7 ms`) | `1278.8 tok/s` (`2985.2 ms`) | **`1278.5 tok/s`** (`2986.0 ms`) | **`1283.2 tok/s`** | **`+8.26%`** | `-0.02%` (均值 **`+0.50%`**) |
| `~8192` (`n = 7626`) | `1097.8 tok/s` (`6947.8 ms`) | `1189.2 tok/s` (`6413.7 ms`) | **`1206.9 tok/s`** (`6318.8 ms`) | **`1210.8 tok/s`** | **`+9.94%`** | **`+1.49%`** (均值 **`+1.86%`**) |
| `~16384` (`n = 15262`) | `1049.2 tok/s` (`14549.8 ms`) | `1123.0 tok/s` (`13592.3 ms`) | **`1156.9 tok/s`** (`13194.4 ms`) | **`1156.9 tok/s`** | **`+10.27%`** | **`+3.02%`** (`-398 ms`) |

随着上下文增长，Sparse Attention 暂存（Item 1）与 Block Indexer 优化（Item 2）的收益持续放大，在 `~16K` 预填充下较 `m2max_prev` 再提速 **`+3.02%` ~ `+3.86%`**，较 `splash-m1` 累计提速 **`+10.27%` ~ `+10.53%`**（单次请求缩短约 `1.36 s` TTFT）。

---

## 4. 解码与端到端对比

### 4.1 固定草稿块（`--verify-rows all`，A–B–C–C–B–A）

默认 `--verify-rows auto` 会依据进程启动测得的步长成本表动态选择每步验证行数，贪婪采样在不同运行间可能走入不同文本分支，草稿接受率在 `0.20–0.34` 之间波动。开启 `--verify-rows all` 后，单 lane 常规步按 **8 行**草稿块验证，`m2max_prev` 与 `m2max_new` 在全部 4 组提示词上的输出文本 `SHA-1`、解码步数与草稿接受率 **100% 一致**。

> 2026-12-14 更正行数口径，原测量值保留。[用量上限](../runtime/metal/abi/ExecutionGeometry.h#L6)区分 8 行草稿块和 16 行目标验证上限。[固定步](../runtime/model/StepCosts.cpp#L239)每 lane 最多 8 行。上表 Item 4 的 16 行启动校准与本节是两项独立测量，单 lane 的 `all` 对照无法隔离 9–16 行免 gather 的收益。

| 场景 | 指标 | `splash-m1` | `m2max_prev` (`1a0a4528`) | `m2max_new` (Items 1–4) | vs `splash-m1` | vs `m2max_prev` |
|---|---|---:|---:|---:|---:|---:|
| **短上下文热态 (`n = 572`, 输出 `256`, R2)** | 解码吞吐 | `89.96 tok/s` (`acc=0.262`*) | `84.98 tok/s` (`acc=0.234`) | **`85.70 tok/s`** (`acc=0.234`) | —* | **`+0.85%`** |
| | 硬件单步耗时 | `31.43 ms/step` | `30.89 ms/step` | **`30.62 ms/step`** | **`+2.65%`** | **`+0.86%`** |
| **中长上下文 (`n = 3989`, 输出 `256`)** | 预填充吞吐 | `1163.3 tok/s` | `1254.3 tok/s` | **`1278.7 tok/s`** | **`+9.92%`** | **`+1.95%`** |
| | 解码吞吐 | `69.29 tok/s` (`acc=0.185`*) | `79.96 tok/s` (`acc=0.233`) | **`80.73 tok/s`** (`acc=0.233`) | **`+16.52%`** | **`+0.97%`** |
| | 硬件单步耗时 | `33.14 ms/step` | `32.83 ms/step` | **`32.51 ms/step`** | **`+1.94%`** | **`+0.97%`** |
| | 端到端总耗时 | `7151.7 ms` | `6408.7 ms` | **`6317.3 ms`** | **`+13.21%`** | **`+1.45%`** |
| **长上下文 (`n = 15702`, 输出 `256`)** | 预填充吞吐 | `1072.3 tok/s` | `1141.2 tok/s` | **`1185.2 tok/s`** | **`+10.53%`** | **`+3.86%`** |
| | 解码吞吐 | `71.32 tok/s` (`acc=0.203`*) | `68.06 tok/s` (`acc=0.183`) | **`69.10 tok/s`** (`acc=0.183`) | —* | **`+1.52%`** |
| | 硬件单步耗时 | `34.02 ms/step` | `33.45 ms/step` | **`32.95 ms/step`** | **`+3.25%`** | **`+1.50%`** |
| | 端到端总耗时 | `18284.1 ms` | `17580.3 ms` | **`17008.4 ms`** | **`+7.50%`** (`-1.28 s`) | **`+3.36%`** (`-572 ms`) |

*\*注：`splash-m1` 预填充全走 Metal FP32/BF16，而 `m2max` 门控投影走 FP16 ANE，首 token 细微舍入差异使 `splash-m1` 进入另一条草稿文本轨迹（接受率不同）；脱离接受率影响直接比较硬件单步耗时（`ms/step`），`m2max_new` 在短上下文（`30.62 vs 31.43 ms`）、4K（`32.51 vs 33.14 ms`）与 16K（`32.95 vs 34.02 ms`）下均快于 `splash-m1` 与 `m2max_prev`。*

### 4.2 默认生产配置（`--verify-rows auto`，A–B–C–C–B–A）

在默认 `--verify-rows auto` 模式下，三版本的硬件单步耗时与端到端总耗时表现一致向好：

| 场景 | `splash-m1` | `m2max_prev` (`1a0a4528`) | `m2max_new` (Items 1–4) | `m2max_new` vs `m1` | `m2max_new` vs `prev` |
|---|---:|---:|---:|---:|---:|
| 短上下文 (`~571 + 256`) 单步耗时 | `31.45 ms/step` (`acc=0.272`) | `31.19 ms/step` (`acc=0.242`) | **`31.04 ms/step`** (`acc=0.217`) | 步耗时 **`+1.32%`** | 步耗时 **`+0.50%`** |
| `~4K + 256` 端到端总耗时 | `7235.7 ms` (`pf 1155.5`) | `6811.3 ms` (`pf 1247.6`) | **`6584.5 ms`** (`pf 1264.5`) | **`+9.89%`** | **`+3.44%`** |
| `~16K + 256` 端到端总耗时 | `18315.7 ms` (`pf 1054.3`) | `17112.7 ms` (`pf 1125.0`) | **`16988.9 ms`** (`pf 1148.8`) | **`+7.81%`** | **`+0.73%`** |

---

## 5. 内核级 `decode-profile --census on` 剖面（`--weights auto --kv-format int8 --verify-rows all`）

在常驻 PLE、无网络/HTTP 开销的纯 Metal GPU 融合命令普查中，`m2max_new` 在 2K 与 16K 上下文下的主要内核分布如下：

| 指标 / Pipeline | 2K 上下文 (8 行草稿块) | 16K 上下文 (8 行草稿块) | 说明 |
|---|---:|---:|---|
| 融合单步中位 GPU 耗时 | **`31.01 ms`** (wall `31.29 ms`) | **`32.35 ms`** (wall `32.67 ms`) | 基线 auto 的 `33.29 ms` 使用动态行数，两者工作量可能不同 |
| `moe_expert_gguf_mma_m8_gate_up` | `7.534 ms` (40 次) | `8.613 ms` (40 次) | 原地直读（`narrowRows = 16`） |
| `moe_expert_gguf_mma_m8_down` | `4.090 ms` (40 次) | `4.641 ms` (40 次) | 原地直读（`narrowRows = 16`） |
| `moe_gather_rows`（解码阶段） | **`0 次` (`0.000 ms`)** | **`0 次` (`0.000 ms`)** | 本组覆盖单 lane 的 8 行步。16 行可用 `decode-profile --step-rows 16` 单测 |
| `gguf_decode_sgf_q80_l1_a` | `2.633 ms` (162 次) | `3.044 ms` (162 次) | `--weights auto` 下的 Q8_0 投影 |
| `attention_q8_sparse_sgf_kv2_g8_vt` | **`1.277 ms`** (10 次) | **`2.061 ms`** (10 次) | Item 1 INT8 KV + Query 暂存优化 |
| `verify_gdn_fused_table16f_vh32_f32` | `1.440 ms` (30 次) | `1.406 ms` (30 次) | GDN 状态递推验证 |
| `block_indexer_select_tree` | `0.132 ms` (10 次) | `0.210 ms` (10 次) | Item 2 零桶 SIMD 归约 |
| `block_indexer_score_tree_sgf` | **`0.076 ms`** (10 次) | **`0.163 ms`** (10 次) | Item 2 16-byte XOR Swizzle |

---

## 6. 架构预算与正确性校验记录

- **架构行数预算**：`python3 dev/tools/check_architecture.py` 通过（`runtime/engine: 35944 / 35944`）。
- **全设备执行计划黄金校验**：`kernel-selection` 覆盖 23 款设备共 9,470,926 个执行计划与 3,142 条 Metal pipeline 全部通过；[kernel_selection_golden.txt](../dev/tests/engine/kernel_selection_golden.txt) 仅更新 Apple7/8 (`7,*`、`8,*`) 的 9–16 行 MoE 原地直读组，Apple9/10/11 改动行数为 **`0`**。
- **引擎与算子测试**：`execution-plans`、`operator-workspace`、`linear-plan`（CPU + Metal）、`qwen4-kernels`（含 `bitwise`）、`gguf-projection`（48 种量化格式 + Apple7/8 `prefill split-K` S2–S16 `bitwise`）、`gguf-moe`（含流式专家槽位置换与 `bitwise`）、`attention-variants`、`q8-chunked-prefill`、`q8-flash-attention`（至 32K 稀疏树注意力）全部通过。

## 7. 单独复测 MoE 原地读取上限

2026-12-14，`daff3adc` 将 Apple7/8 的 [MoE 直读上限](../runtime/ops/KernelCalibration.hpp) 恢复为 **8 行**。在当时的分支上，16 行版比 8 行版少 40 次 gather，融合 GPU 耗时平均增加 0.35%，墙钟耗时每 token 减少 0.21%。两项差异的配对区间均包含零，尚无稳定加速证据。

### 方法与版本

在同一台 38 核 M2 Max 上使用第 1 节的 Qwen4 Q4_K_M 和 DFlash2，固定单 lane、2,048 token 提示、INT8 KV、BF16 激活、FP32 状态。每次都强制验证 16 行，表中 8 和 16 指允许原地读取的行数上限。单 lane 的 `--verify-rows all` 常规步只有 8 行，需显式指定 `--step-rows 16` 才能测到这项差异。

```sh
build/engine-tests/decode-profile build/splash.metallib "$MODEL_ROOT" \
  --widths 1 --kv-format int8 --prompt-tokens 2048 --cycles 48 \
  --verify-rows all --attribute off --census on --census-cycles 8 \
  --activations bf16 --step-log on --step-rows 16
```

- **独立移植**。A 为上游 1.8.1 `26030393`，B 为 8 行版 `7302e0bf`，C 为 16 行版 `d988c081`。B 和 C 的 Metal 库完全相同。测试顺序为 ABC、CBA、BCA、ACB、CAB、BAC。两项移植归档于 [`codex/apple78-moe16-retest`](https://github.com/yeli19950109/splash-m2/tree/codex/apple78-moe16-retest)。
- **当前分支**。D 为回退后的 8 行版 `daff3adc`，E 为回退前的 16 行版 `2b851e15`。两版共用 Metal 库，均含 #166、#167。测试顺序为 DE、ED、ED、DE、DE、ED。重建 D 后的 `decode-profile` 与受测二进制逐字节一致。
- **计时**。每版预热一次后串行测试。每次独立启动，记录 48 个融合 GPU 周期的中位数，再对六轮取算术平均。另用 8 个周期回放统计内核。监测未发现其他推理测试进程重叠，仍有桌面等后台 GPU 占用。

### 每轮融合 GPU 时间（ms）

| 轮次 | A 上游 | B 独立 8 行 | C 独立 16 行 | D 分支 8 行 | E 分支 16 行 |
|---|---:|---:|---:|---:|---:|
| 1 | 41.69 | 43.34 | 41.86 | 42.13 | 42.85 |
| 2 | 40.93 | 41.77 | 41.15 | 41.95 | 42.39 |
| 3 | 42.03 | 42.90 | 42.53 | 41.53 | 41.05 |
| 4 | 42.61 | 42.40 | 42.31 | 42.55 | 41.33 |
| 5 | 40.81 | 42.20 | 41.58 | 41.57 | 42.37 |
| 6 | 41.07 | 41.77 | 41.79 | 41.26 | 41.87 |
| 均值 | 41.523 | 42.397 | 41.870 | **41.832** | **41.977** |
| 中位数 | 41.380 | 42.300 | 41.825 | 41.760 | 42.120 |

下表用六轮同轮差值和 t 分布估算 95% 区间，样本量较小。负数表示 16 行版耗时更短。

| 对照 | 平均差（ms） | 相对变化 | 16 行版更快 | 近似 95% 区间（ms） |
|---|---:|---:|---:|---:|
| C − B | −0.527 | −1.24% | 5/6 | [−1.090, +0.037] |
| C − A | +0.347 | +0.83% | 1/6 | [−0.075, +0.768] |
| E − D | +0.145 | +0.35% | 2/6 | [−0.710, +1.000] |

在 `m2max` 上，墙钟时间从 17.832 降至 17.795 ms/token，两版各胜三轮，差值区间为 [−0.152, +0.079] ms/token。16 行直读把每周期调度数从 1,140 降至 1,100。回放中省去的 gather 约为 0.170 ms，Down 耗时增加约 0.211 ms。回放分项不能直接相加推算融合周期耗时。

**异常与一致性**。30 次正式运行的 1,440 个周期中，超过 60 ms 的 60 个周期恰好是每次启动的前两个。其余 1,380 个周期最高 47.09 ms。排除前两步再比较，E 仍比 D 慢 0.41%。本轮未复现此前持续多步的异常，无法确定上次异常的原因。全部运行的输出摘要均为 `aa49e6a1a81d1bb1`，平均 2.48 token/周期，专家路由直方图一致。

**回归检查**。`execution-plans`、`model-execution-plans`、`operator-workspace` 和 `gguf-moe`（Q4_K、Q6_K、Q2_0、IQ4_XS、NVFP4）通过。`kernel-selection` 验证了 23 种设备、8,533 组调度记录及 3,606 条 Metal pipeline。只有 Apple7/8 的 144 组调度快照改变。

## 8. 列投影修复与单行解码

[#149 的拆分记录](https://github.com/paperniuk/splash/pull/149#issuecomment-7685204072)中第 7 个计时 token 的分歧发生在 [#166](https://github.com/paperniuk/splash/pull/166) 早期版本 `efeab6e1`。旧 Split-K 改变了 FP32 归约顺序。修订版 `90243000` 恢复上游分区策略，以 `gguf_column_l_ordered` 对符合条件的 1–2 行 HyperLow 下投影按原次序求和。`m2max` 通过 `3ffb048b` 引入该修复，保留上游 1.8.1 的逐流归一化和本地融合上投影。

- **输出核对**。第 7 个计时 token 从 `60552` 恢复为上游的 `10776`。单行聊天、计数、双行聊天和 DFlash2 分别核对 48、128、48、34 个 token ID，共 258 个，全部与 `26030393` 相同。合入 [#167](https://github.com/paperniuk/splash/pull/167) 后的 `2b851e15` 也通过了这四组对照。该验证仅覆盖固定测试轨迹，`auto` 仍可能选择不同的验证行数。
- **独立 #166**。38 核 M2 Max 上按 ABBA 复测，单行 GPU 吞吐从 52.83 提升至 56.71 tok/s（+7.3%），四次输出摘要均为 `757939e8e98e3185`。
- **分支组合**。单行按 A–B–C–C–B–A 测量，每次 48 个周期。A 为 `fde4e64a`（57.01 tok/s），B 加入 #166（59.10 tok/s），C 再加入 #167（60.51 tok/s）。A 与 B 的输出摘要不同，B 和 C 均与上游一致。该组与独立 #166 的基线不同，不能叠加百分比或将单行吞吐变化直接用于预测 DFlash2 服务性能。

## 9. MoE 单行配对复测

2026-12-23，38 核 Apple M2 Max，64 GiB，macOS 27.4。比较上游 apple7-m1-1.9.1（`8f16763d`）、仅加入精简单行改动的上游版（`5f62c76d`），以及 `m2max` 调整前（`2df0440d`）和调整后的版本。两组对照分开测量。

只在 38 核 Apple8 上为单行解码配对。路由专家的 Gate 和 Up 均须为 Q4_K，共享专家的两个格式须相同且为 Q4_K 或 Q8_0。按每层实际权重判断。SC117 的 UD-Q4_K_XL 在 40 个目标层中命中 24 层，另 16 层的 Q5_K 与 Q8_0 组合沿用上游分割归约。OpenUncensored 的 Q4_K_M 命中 40 层。多行和预填充沿用上游的 MoE 调度与着色器。

### 与上游的单行对照

| 模型 | 上游 ms/步 | 加入单行配对 ms/步 | 耗时变化 |
|---|---:|---:|---:|
| SC117 | 17.070 | 16.638 | -2.53% |
| OpenUncensored | 16.204 | 15.669 | -3.30% |

### 与原 m2max 的固定行数对照

| 模型 | 模式 | 改动前 ms/步 | 改动后 ms/步 | 耗时变化 |
|---|---|---:|---:|---:|
| SC117 | 单行 | 16.873 | 16.605 | -1.59% |
| SC117 | 两行复制 | 21.495 | 19.900 | -7.42% |
| SC117 | 固定 8 行 | 29.295 | 28.810 | -1.66% |
| OpenUncensored | 单行 | 15.212 | 15.175 | -0.25% |
| OpenUncensored | 两行复制 | 20.845 | 19.062 | -8.55% |
| OpenUncensored | 固定 8 行 | 28.720 | 28.043 | -2.36% |

每组按 ABBA 顺序串行运行，每次 96 个解码周期，取后 88 步 GPU 时间中位数，再对每版各轮取均值。上游单行及 m2max 的 SC117 单行加跑 BAAB。固定行数时同一模型、模式的输出摘要均一致。两行复制用于触发内核，不能据此推算正常的生成吞吐。

自动调度单独预热单行管线，并按上游分组采集验证成本，避免跳过单行采样点。自动模式会按实测成本改变验证行数，出现不同输出，不能将每个 token 的耗时差直接归因于单行优化。

复测使用 `build/engine-tests/decode-profile build/splash.metallib MODEL_ROOT`，两个模型共用 Qwen4-35B-A3B-DFlash2 草稿。固定参数为 `--prompt chat --prompt-tokens 2048 --cycles 96 --answer-tokens 2048 --widths 1 --kv-format int8 --weights auto --activations bf16 --state-format fp32 --expert-memory auto --ple-memory auto --attribute off --census on --census-cycles 8 --step-log on`。固定模式加 `--verify-rows all`，分别配 `--plain 1`、`--plain 2` 或 `--step-rows 8`。自动模式加 `--verify-rows auto --warmups on --warmup-widths 1`。

自动模式下，精简上游版与纯上游相比，OpenUncensored 的 GPU 单步耗时增加 0.15%，墙钟每 token 从 10.31 增至 10.65 ms（+3.2%）。八次中出现六种输出摘要，计时步骤均为多行，未直接调用单行配对。与原 m2max 相比，集成后的 OpenUncensored 墙钟每 token 从 12.90 降至 12.32 ms，SC117 从 11.50 降至 11.14 ms。自动模式的结果属于观察值，无法说明稳定提速或排除退化。
