# Apple M2 Max 真实模型基准测试与第 0–4 项移植对比

2026-12-11 · Apple M2 Max (38-core Apple8 GPU, 12-core CPU, 64 GiB 统一内存) · Qwen4-35B-A3B · Splash `m2max`

本文记录 [Apple M2 Max 推理优化移植与演进分析](./m2-max-porting-analysis.md) 中 **第 0–4 项** 落地筛选后的内核级归因与真实模型端到端服务对比结果。所有服务级测试均采用 **A–B–C–C–B–A** 六轮对称交叉顺序在静默 GPU 上串行执行，以抵消热态与频率漂移。

---

## 1. 测试配置与对比版本

### 硬件与服务参数

- **硬件**：Apple M2 Max（Apple8 GPU 38 核，CPU 12 核，统一内存 64 GiB，热态全程 `nominal`）
- **目标模型**：`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M`（专家常驻 18,641 MiB，PLE 流式读取 + 233 MiB 行缓存）
- **草稿模型**：`Qwen4-35B-A3B-DFlash2`（BF16，16-row 树验证）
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
| **Item 4** | 放宽 Apple7/8 `moe.narrowRows` 至 `16` 行 | **保留** | [KernelCalibration.hpp](../runtime/ops/KernelCalibration.hpp) 将 Apple7/8 `moe.narrowRows` 从 `8` 提升至 `16`（保持 8-row MMA tile，按 `RoutedInputPair` 直读有效路由行），完整覆盖单 lane 9–16 行验证步并省去每步 40 次 `moe_gather_rows` 调度。`splash serve` 启动实测 16-row 单步耗时从 `42.52 ms`（`m2max_prev`）/ `42.02 ms`（`splash-m1`）降至 **`38.15–40.30 ms`（中位 `38.92 ms`，`-7.4%` ~ `-8.5%`）** |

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

### 4.1 固定完整草稿树轨迹（`--verify-rows all`，A–B–C–C–B–A）

默认 `--verify-rows auto` 会依据进程启动测得的步长成本表动态裁剪每步验证的草稿行数，导致贪婪采样在不同运行间走入不同文本分支、草稿接受率在 `0.20–0.34` 之间波动。开启官方确定性评测参数 `--verify-rows all` 后，每步固定验证完整 16 行草稿块，`m2max_prev` 与 `m2max_new` 在全部 4 组提示词上的输出文本 `SHA-1`、解码步数与草稿接受率 **100% 一致**：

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

| 指标 / Pipeline | 2K 上下文 (16-row 完整验证) | 16K 上下文 (16-row 完整验证) | 说明 |
|---|---:|---:|---|
| 融合单步中位 GPU 耗时 | **`31.01 ms`** (wall `31.29 ms`) | **`32.35 ms`** (wall `32.67 ms`) | 16K 全 16 行验证仍优于基线 auto 的 `33.29 ms` |
| `moe_expert_gguf_mma_m8_gate_up` | `7.534 ms` (40 次) | `8.613 ms` (40 次) | 原地直读（`narrowRows = 16`） |
| `moe_expert_gguf_mma_m8_down` | `4.090 ms` (40 次) | `4.641 ms` (40 次) | 原地直读（`narrowRows = 16`） |
| `moe_gather_rows`（解码阶段） | **`0 次` (`0.000 ms`)** | **`0 次` (`0.000 ms`)** | 1–16 行验证步彻底消除 gather |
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
