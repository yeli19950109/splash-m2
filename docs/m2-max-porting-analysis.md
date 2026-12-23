# Apple M2 Max 推理优化移植与演进分析

2026-12-23 · Apple M2 Max (38-core Apple8) · Qwen4-35B-A3B · Splash `m2max`

**12 月 23 日更新。** 已合入 1.9.1 的 Apple7/8 上游分支（`8f16763d`）。MoE 多行解码和预填充沿用上游。38 核 M2 Max 的专用单行条件和测量结果见[解码对照](./m2-max-benchmark-results.md#9-moe-单行配对复测)。

**12 月 14 日更新。** `m2max` 已合入 [Shadow SAM（#168）](https://github.com/paperniuk/splash/pull/168) 的 `97e1ad57`，在自适应验证时为代码回写提供 JSON 转义和 diff 行前缀候选。升级时需同时更新 Python 服务端和原生引擎。详见[第 5.1 节的适用条件和实测限制](#51-strata-复查与-m2-max-实测2026-12-14)。

**1.8.2 历史记录。** 合入 [apple7-m1-1.8.2 的 `9fbac1ee`](https://github.com/paperniuk/splash/commit/9fbac1eeda90a5836629f0e8c01a4c333bb0d211)，稀疏注意力沿用新版的 KV 布局与 NVFP4 加载方式，保留本地 INT8 查询分块暂存。oQh 的 trellis 专家使用上游专用路径。下文历史测量仍对应各自的版本。

在 1.8.1 上，`3ffb048b` 修复 HyperLow 输出差异，`2b851e15` 加入单行 MoE 专用内核。`67d58c5a` 的第 1–3 项保留，第 4 项在 12 月 14 日独立复测后撤回。详见[分支复测](./m2-max-benchmark-results.md#7-单独复测-moe-原地读取上限)。

- **长上下文与预填充轨**：已完成 **Sparse Attention INT8 KV + Query 暂存**（Item 1，该内核解码 `-18.5%` ~ `-19.9%`、4K 预填充 `-11.4%`）、**Block Indexer XOR Swizzle + 零分 SIMD 归约**（Item 2，16K `score_tree` `-19.5%`）与 **MMA Prefill 128 线程 Split-K Staging**（Item 3，保留 `SplitStage = true`，经硬件归因剔除两项 38 核负收益改动）；后续面向超长上下文（`>= 64K`）推进 **QSA 历史分段 Top-K**（Item 7）及 **GDN Prefill v8 对照实测**（Item 8）。
- **DFlash2 服务**。Apple7/8 的多行 MoE 采用上游输入收集和内核。3–4 行专家独立寄存器列路径（第 6 项）在 8–16 行 `pooled` 测试中慢约 10.5%，已归档至 `exp/m2max-moe-column-3-4-rows`（`85e21579`）。代码回写使用第 5.1 节的变换查找，仍由目标模型验证。
- **单 token 解码**。已合入 [#166](https://github.com/paperniuk/splash/pull/166) 的有序下投影和 [#167](https://github.com/paperniuk/splash/pull/167) 的单行 Gate/Up。第 10 项的无分组静态网格仍是独立候选。

本文基于源码对比与 38 核 M2 Max 硬件实测持续演进；所有新增内核与校准参数严格门控在 Apple7/8，保持 Apple9+ 执行计划零变更。

## 源码快照与 `m2max` 当前基线

| 来源 | 分支 / 固定提交 | 代码入口 / 链接 |
|---|---|---|
| Splash (`m2max`) | 1.9.1 / `8f16763d`，本次调整前为 `2df0440d` | [MoE 调度](../runtime/ops/MoE.cpp) · [内核校准](../runtime/ops/KernelCalibration.hpp) · [基准报告](./m2-max-benchmark-results.md) |
| Splash PR #144 | `perf/apple7-m1-qwen4-kernels` / `159d7a1a`（底座 `1.7.8-m1`） | [paperniuk/splash#144](https://github.com/paperniuk/splash/pull/144) |
| Strata | `main` / [7db50583](https://github.com/Niko1221/Strata/tree/7db50583baa0cb355bcb156cd51651260c771546) → [68d642db](https://github.com/Niko1221/Strata/tree/68d642db54d4e41054f74ff09d9d173dbcaa446d) | `reference-only/Strata/engine/metal/` |
| llama.cpp | `master` / [d521ac52](https://github.com/ggml-org/llama.cpp/tree/d521ac526c4ab4e6669b1ef66a8903282e026e21) | `reference-only/llama.cpp/ggml/src/ggml-metal/` |
| MLX-LM | `main` / [3c5fda5c](https://github.com/ml-explore/mlx-lm/tree/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca) | `reference-only/mlx-lm/mlx_lm/` |

Splash 源码链接指向本分支，历史测量按各节标注的提交复现。三个外部参考仓库为深度 1 克隆；MLX-LM 分析止于该仓库可见的 Python 调度与内嵌 Metal 源码（`mx.gather_qmm` 位于 MLX 核心库）。

### `m2max` 当前实现与来源

1. **列投影与 Hyper-connection**。保留 `ec0a7e02` 的 `column_dot_live` 单行特化和每流一个 SIMD 组的融合上投影。`fde4e64a` 采用 1.8.1 的逐流归一化与小批量浮点投影。`3ffb048b` 恢复上游列分区策略，在符合条件的 1–2 行 HyperLow 下投影中使用[有序归约](../runtime/metal/kernels/decode/linear_gguf_ordered.metal)，修复旧 Split-K 改变 FP32 累加顺序导致的[输出分歧](./m2-max-benchmark-results.md#8-列投影修复与单行解码)。
2. **MoE**。单行解码使用专用 Gate/Up 的条件是 38 核 Apple8、一个共享专家、路由 Gate 和 Up 均为 Q4_K、共享 Gate 和 Up 同为 Q4_K 或同为 Q8_0。其他格式与多行步骤沿用上游。单行管线单独预热，自动验证仍采用上游的成本分组。[执行计划](../runtime/ops/MoE.hpp) · [内核选择](../runtime/ops/KernelSelection.cpp) · [MMA 内核](../runtime/metal/kernels/shared/moe_gguf_mma.metal)
3. **Prefill ANE Offload**（`609cd077`、`1a0a4528`）：合入 `ops::AneMixer`，默认在 `m2max` 开启 gates-only 模式将 GDN / Attention 门控投影卸载至 FP16 ANE。[ANE Mixer](../runtime/ops/AneMixer.cpp#L115)
4. **Sparse Attention INT8 KV 暂存、Block Indexer 优化与 Split-K 128 线程暂存**（`67d58c5a`）：为 INT8 KV 稀疏注意力启用 Query 分块暂存与 32-token `K/V/scale` 协作暂存（省 1 次屏障与 8× 重复读 K）；为 Apple7/8 Block Indexer 加入 16-byte XOR Swizzle 与首轮零桶 `simd_sum` 归约；为 Split-K 预填充启用 128 线程 `stage_half_group` 减半寄存器负载。[Sparse Attention](../runtime/metal/kernels/common/sparse_attention_sgf.h) · [Block Indexer](../runtime/metal/kernels/shared/block_indexer.metal) · [MMA Tile](../runtime/metal/kernels/common/gguf_mma_tile.h)

**历史基准 `67d58c5a` 的真实模型表现（38 核 M2 Max，`Qwen4-35B-A3B Q4_K_M` + `DFlash2`，`--kv-format int8 --weights auto`，六轮 A–B–C–C–B–A 对称交叉）**：
- **预填充**：`512`–`16384` 上下文较 `1.8.0-m1` 全面提速 **`+8.26%` ~ `+10.53%`**（其中 `67d58c5a` 在 `16K` 下较 `1a0a4528` 再快 **`+3.02%` ~ `+3.86%`**，单次 16K 请求省约 `1.36 s` TTFT）。
- **16-row 验证单步耗时**：启动实测从 `42.02 ms`（`1.8.0-m1`）/ `42.52 ms`（`1a0a4528`）降至 **`38.15–40.30 ms`（中位 `38.92 ms`，`-7.4%` ~ `-8.5%`）**。 这组启动数据同时包含多项改动，不能单独归因于第 4 项。
- **固定轨迹（`--verify-rows all`）端到端**：`~4K + 256` 总耗时较 `1.8.0-m1` 快 **`+13.21%`**（较 `1a0a4528` 快 **`+1.45%`**，解码吞吐 `80.73 tok/s`）；`~16K + 256` 总耗时较 `1.8.0-m1` 快 **`+7.50%`**（较 `1a0a4528` 快 **`+3.36%`**，16K 解码单步快 **`+1.50%`**）。默认 `--verify-rows auto` 下 `~4K + 256` 与 `~16K + 256` 总耗时亦分别较 `1.8.0-m1` 快 **`+9.89%`** 与 **`+7.81%`**。

## 分轨演进总表

| 优先级 | 状态 | 轨道 | 候选 | 来源 | 实测结果 / 预期可观察变化 | 主要风险与边界 |
|---|---|---|---|---|---|---|
| **0** | ✅ 已完成 | 前置归因 | `decode-profile --census on --experts on` | Splash 内置 | 已完成 2K/16K Plain 与 DFlash2 普查、专家直方图及 4K/16K 预填充归因 | 采集 `--census/--experts` 时需常驻 PLE（避免与流式 `hostBeside` 冲突） |
| **1** | ✅ 已完成 (`67d58c5a`) | 长上下文 / Prefill | Sparse Attention INT8 KV + Query 暂存 | PR #144 | **解码该内核 `-18.5%` ~ `-19.9%`**（16K: `2.162→1.738 ms`），**4K 预填充 `-11.4%`** | 已兼容 `SplashKvNvfp4` 并修复 `kValStride=36` 4 字节对齐读取 |
| **2** | ✅ 已完成 (`67d58c5a`) | 长上下文 / Prefill | Block Indexer XOR Swizzle + 零分 SIMD 归约 | PR #144 | **16K `score_tree_sgf` `-19.5%`**（`0.174→0.140 ms`）；保留 `kSelectBits=11` | 已剔除 1024 线程下触发动态下标栈溢出的 `vals[8]` 局部缓存 |
| **3** | ✅ 部分采用 (`67d58c5a`) | 长上下文 / Prefill | MMA Prefill 128 线程 Split-K Staging | PR #144 | **保留 `SplitStage=true`**（`split_bf16/bf16` 比值改善）；剔除两项退化子改动 | `kStride=kStep+4`（2-way bank conflict）与窄 N 分档（38 核尾波）实测退化已回退 |
| **4** | 已撤回（`daff3adc`） | DFlash2 服务 | Apple7/8 MMA 直读上限 8 → 16 行 | `67d58c5a` | 强制 16 行时，扩展版每步少 40 次 gather，平均 GPU 耗时增加 0.35% | 1.9.1 多行沿用上游，16 行版归档于 `codex/apple78-moe16-retest` |
| **5** | ⏳ 待推进 | DFlash2 服务 | 查找候选续写集中度信号（CPU 观测先行） | llama.cpp | 抑制发散前缀的无效复制链，把验证预算留给 DFlash2 | 纯 CPU、可并行实施；用有效 tok/s 而非接受率判优 |
| **5.1** | 已合入（`97e1ad57`） | 代码回写 | JSON 转义与 diff 行前缀查找 | Strata | `auto` 下缩短了两组代码回写的请求时间 | `all` 不启用，普通写作尚无稳定收益证据 |
| **6** | ❌ 实测归档 (`85e21579`) | DFlash2 服务 | 3–4 行专家独立寄存器列路径 | Strata、llama.cpp | 三种寄存器设计均通过验证但 8–16 行 `pooled` 慢于 8-row MMA **+10.5%** | Apple8 同 PSO 静态寄存器悬崖 + `8×8×8` 矩阵单元快于 96–128 条标量 FMA；已归档 `exp/m2max-moe-column-3-4-rows` |
| **7** | ⏳ 待推进（>=64K 优先） | 长上下文 / Prefill | QSA 历史分段 Top-K | MLX-LM | 16K 下 Indexer 仅占预填充 `0.76%`；主要面向 `>=64K–1M` 压进 48 MB SLC | 归并内核须足够轻，避免在 `<=16K` 引入额外开销 |
| **8** | ⏳ 待推进 | 长上下文 / Prefill | GDN Prefill v8（2 行/线程）对比 `1.8.0-m1` BF16 暂存 | PR #144 | `gdn_scan` 占 4K/16K 预填充 `5.3%–5.9%`（16K `782 ms`），`prepare` 占 `0.5%` | 须与 `1.8.0-m1` BF16 暂存做 ABBA 对照；量级跃迁需 chunkwise MMA |
| **9** | ⏳ 待推进 | 低风险微优化 | `ple.key/value` 复用 `PreparedInput`、`draft` vec4、`dispatch_apply`、`hyper_mix_vec4`、`gguf_float` `_r8`、MLX `DirectSpanChain` | PR #144 | 单项占比多在 `<0.5%`（`0.05–0.3 ms`/步），可按需独立切片合入 | 逐项独立验证，确保不改变 Apple9+ 行为 |
| **10** | ⏳ 待推进（仅评测工具） | 纯单 token | `rows == 1` 无分组静态网格快路径 | llama.cpp、MLX-LM | 仅服务 `decode-profile --plain 1`（`splash serve` 生产环境强制带草稿模型） | 仅限 `rows == 1`；绝不泛化到多行验证（否则损失 >2× 专家复用） |

> **选择条件应跟工作量走。** 硬件差异放在 `KernelCalibration`，工作量差异由有效路由数、每专家行数、网格占用率与缓存布局决定，不按模型名或单一量化名硬编码整条路径。同时遵守上游分支契约：**所有新增路径必须门控在 Apple7/8，不改变 Apple9+ 的 kernel-selection golden 与行为。**

---

## 0. 前置基线归因（`--census on --experts on`）（✅ 已完成）

[decode_profile.mm](../dev/benchmarks/decode_profile.mm#L26) 内置 `--census on` 与 `--experts on`，可在**单个融合命令内**按 pipeline 统计背靠背耗时并输出每层专家路由复用直方图。

### 实测归因关键发现（`1a0a4528` 基线 vs `67d58c5a` 优化后）

1. **Plain 1-token（2K 上下文）**：基线中位融合单步 `17.55 ms`，前五大热点依次为 `gguf_column_fused`（`2.231 ms`）、`moe_expert_gguf_mma_m8_gate_up`（`1.935 ms`）、`attention_q8_sparse_sgf_kv2_g8_vt`（**`1.581 ms`**，即便在 2K 已排全模型第 3）、`gguf_column_l`（`1.412 ms`）、`gguf_column_u`（`1.302 ms`）。
2. **DFlash2 服务（2K / 16K 上下文）**：
   - 基线 1-lane 预热步长阶梯为 `1-1: 19.02 ms`、`2-2: 22.89 ms`、`3-3: 24.98 ms`、`4-8: 30.86 ms`、`9-9: 36.13 ms`、**`10-16: 42.66 ms`**。`67d58c5a` 的 10–16 行预热降至 `39.51–39.82 ms`，该测量包含第 1–4 项改动。
   - **专家路由复用直方图**（`1 / 2-4 / 5-8 / 9-16 / 17+` 条路由）：DFlash2 单步每层平均激活 **`18.2–30.8` 个去重专家**，其中 `1` 条路由约 `9.7–17.5` 个、**`2–4` 条路由约 `6.8–11.4` 个**、`5–8` 条路由约 `1.0–5.3` 个。`--weights auto --verify-rows all` 下 `moe_expert_gguf_mma_m8_gate_up` + `_down` 合计耗时 `11.62 ms`（2K）/ `13.25 ms`（16K），占整个融合步（`31.01` / `32.35 ms`）的 **`37.5%`–`41.0%`**。
   - **稀疏注意力与索引器**：基线 `attention_q8_sparse_sgf_kv2_g8_vt` 在 2K 为 `1.594 ms`（峰值 `1.933 ms`）、16K 为 `2.162 ms`（峰值 `2.648 ms`）；合入 Item 1 后在 2K 降至 **`1.277 ms`**（峰值 `1.307 ms`），16K（`--weights original` 同口径）降至 **`1.738 ms`**（`-19.6%`）。16K 下 `block_indexer_score_tree_sgf` 从 `0.174 ms` 降至 **`0.140 ms`**（`-19.5%`）。
3. **长提示 Prefill（4K / 16K 纯 Metal 逐内核归因）**：
   - 4K 基线前七大热点：`gguf_prefill_mma_q4k_a`（`23.9%`）、`moe_expert_gguf_mma_m32_gate_up`（`20.2%`）、`moe_expert_gguf_mma_m32_down`（`10.9%`）、`attention_q8_sparse_sgf_kv2_g8_vt`（**`10.9%`，`373.63 ms` → 合入 Item 1 后降至 `331.16 ms`，`-11.4%`**）、`gguf_prefill_mma_q6k_a`（`9.8%`）、`prefill_gdn_scan_vh32`（`5.8%`）、`gguf_prefill_mma_split_bf16_a`（`5.4%`）。
   - 16K（`--weights auto`）下，`attention_q8_sparse_sgf_kv2_g8_vt` 跃升至第 2 大热点（`2878.1 ms`，`19.3%`），纯 Metal 16K 融合预填充由基线 `17125.6 ms` 降至 **`16611.0 ms`（`-515 ms` / `-3.0%`）**；而 `block_indexer_score_sgf`（`64.9 ms`）+ `block_indexer_select`（`48.0 ms`）在 16K 合计仅占 **`0.76%`**，明确了 Item 7（分段 Top-K）应定位于 `>= 64K` 超长上下文。

---

## 1. Sparse Attention INT8 KV + Query 暂存（✅ 已完成 · `67d58c5a`）

### 瓶颈与落地实现

原先 Apple7/8 的 [sparse_attention_sgf.h](../runtime/metal/kernels/common/sparse_attention_sgf.h) 只将转置后的 `V` 暂存到 threadgroup 内存，`G` 个 simdgroup（Qwen4 中 `G = 8`）各自独立查页表并从 device 内存 8× 重复读取同一批 32 个 token 的 `K` 与量化缩放因子；同时全部 4 组 query 块常驻寄存器。

`67d58c5a` 在完整保留 `1.8.0-m1` 的 `SplashKvFormat<CacheElement>::Staged` 与 `SplashKvNvfp4`（`Packed`）路径的前提下，对 `CacheElement == int8_t` 落地了三项改动：
1. **Query 分块暂存**：在 `SparseScratch<int8_t, Group>` 中启用 `kStagedQueryBlocks = 1`，将 4 块中的 1 块放入 `scratch.query_stage` 以降低寄存器压力。
2. **KV 协作暂存（`sparse_gather_kv`）**：每 32-token 步由全部 `32 * G` 线程一次性把转置 `V`、token-major `INT8 K` 及 `key_scales / value_scales` 搬入 threadgroup 内存，消除 8× 重复读 K 与页表查询，并每步减少 1 次线程组屏障。
3. **对齐安全与防 Bank Conflict Padding**：设置 `kValStride = 36`、`kKeyStride = 260`（`Group = 8` 占 `26,080 B`，`Group = 12` 占 `30,176 B`，均 `<= 32 KiB`）；同时将 [paged_attention_sgf.h](../runtime/metal/kernels/common/paged_attention_sgf.h) 中的 `ValueRun<int8_t>::load` 改为通过 4 字节对齐的 `threadgroup const uint *` 读取（`uint2(p[0], p[1])`），消除 `fm * 36 + 4 * fn` 偏移下的 8 字节 `uint2` 非对齐未定义行为。

### 实测收益与验证

- **内核提速**：`attention_q8_sparse_sgf_kv2_g8_vt` 在 Plain 2K 解码下降 **`-18.5%`**（`1.581 → 1.288 ms`），DFlash2 2K 解码下降 **`-19.9%`**（`1.594 → 1.277 ms`），DFlash2 16K 解码下降 **`-19.6%`**（`2.162 → 1.738 ms`），4K 预填充下降 **`-11.4%`**（`373.63 → 331.16 ms`）。
- **测试覆盖**：`qwen4-kernels`（含 `bitwise`）、`attention-variants`、`q8-chunked-prefill`、`q8-flash-attention`（含 `_sparse_sgf_kv2_g8_vt`、`_g12_vt`、`_tree`、`_ragged_trees` 直至 32K）全部通过。

---

## 2. Block Indexer Swizzle 与零分 SIMD 归约（✅ 已完成 · `67d58c5a`）

### 已落地实现与实测筛选

1. **Score 计算 XOR Swizzle（已合入）**：在 [block_indexer.metal](../runtime/metal/kernels/shared/block_indexer.metal) 的 Apple7/8 `Register == true` 路径（`indexer_load_queries`、`indexer_load_index`、`indexer_score_tree` `own` 分支与 `indexer_tile_products_sgf`）中，对 `q` 和 `k` 的 16-byte chunk 施加 `c ^ (row & 7)` 异或置乱并改用 32-bit `uint` 成对读取 `a_pair`，同时保留 `1.8.0-m1` 的 16 KiB `IndexerScoreTile` 联合体（2 TG/core）与 Apple9+ MPP 路径不变。
2. **Select 首轮零分 `simd_sum` 归约（已合入）**：在 `indexer_select_row<Threads>` 首轮（`high == 30`）先用线程局部变量统计 `bin == 0u` 零分数量，再经 `simd_sum` 合并为每 simdgroup 单次 `atomic_fetch_add`，大幅降低 ReLU 零分原子争用；完整保留 `kSelectBits = 11`、`BLOCK_INDEXER_SELECT_THREADS = 1024`、`x.candidates` 收集与 `static_assert(kShardBins == (1u << kSelectBits))` 分片契约。
3. **短历史局部数组缓存（实测剔除）**：实测发现在 `1024` 线程大线程组中引入 `uint vals[8]` 动态循环下标缓存会触发编译器栈分配（`alloca` spill），导致 16K `block_indexer_select_tree` 每次调用反慢 `+1.2 us`，已在最终提交中剔除。

### 实测收益

- 16K 上下文下 `block_indexer_score_tree_sgf` 融合耗时从 `0.174 ms` 降至 **`0.140 ms`（`-19.5%`）**，最快单轮从 `0.166 ms` 降至 **`0.120 ms`（`-27.7%`）**。

---

## 3. MMA Prefill 128 线程 Split-K Staging 与 Prefill Split 档位（✅ 部分采用 · `67d58c5a`）

本项在 38 核 M2 Max 上通过 4K `--attribute on` 逐内核归因拆解验证了 PR #144 的三个子改动，最终**仅保留正收益的 128 线程 Split-K Staging，回退了另外两项在 M2 Max 上显著退化的改动**：

1. **128 线程拆分半组加载（`SplitStage = true`）— ✅ 保留**：在 [gguf_mma_tile.h](../runtime/metal/kernels/common/gguf_mma_tile.h) 新增 `stage_half_group` 与 `PrefillStageLoader<F, SplitStage>`，在 `prefill_tile_split` 中让全部 128 线程各加载/解码 2 个 chunk（而非仅前 64 线程各解码 4 个 chunk），活 payload 寄存器减半。4K 归因中 `gguf_prefill_mma_split_bf16_a / gguf_prefill_mma_bf16_a` 相对耗时比从 `1.1531` 降至 `1.1422`（改善约 `-1.0%`），且 `gguf-projection` 全 48 种格式 S2–S16 Split-K `bitwise` 测试全部通过。
2. **压缩 Stage 步幅 `kStride = kStep + 4` — ❌ 实测回退**：将 `kStride` 设为 `36` half（`18` 个 32-bit word）时，`mma_group` 按 `(8 * i + l.fm) * kStride + 8 * j + l.fn` 读取，`l.fm = 0, fn/2 = 0,1` 落在 bank `0, 1`，而 `l.fm = 7, fn/2 = 2,3` 落在 `18 * 7 + 2,3 = 128, 129 ≡ 0, 1 (mod 32)`，在全部 32 个 lane 上造成 **2-way threadgroup bank conflict**，实测导致 4K 预填充 `gguf_prefill_mma_q4k/q6k` 与 `moe_expert_gguf_mma_m32` 普降 `4%–7%`（总计退化 `+105 ms`）。保持 `kStride = kStep + 8`（`20` word）可无冲突覆盖全部 32 个 bank。
3. **窄 N / 短 K Prefill Split 档位（`kMmaNarrowNPrefillTiers` / `kMmaShortKPrefillTiers`）— ❌ 实测回退**：对 `N = 256`（`hyper.down` `256 x 8192`）在 2048 行取消 Split-K 后网格为 `128` 个 TG，在 32 核 M1 Max 上恰好铺满 `128 / 32 = 4.00` 个整波，但在 **38 核 M2 Max** 上变成 `128 / 38 = 3.37` 波，严重的尾波闲置使 4K 预填充净慢 `+37.6 ms`。保持 `kMmaPrefillTiers = {{8, 512, 8}}` 既能铺满 38 核，又能直接享受上方 `SplitStage = true` 的加速。

---

## 4. Apple7/8 MoE 原地读取上限恢复为 8 行

`67d58c5a` 把 [`moe.narrowRows`](../runtime/ops/KernelCalibration.hpp) 从 8 提高到 16，仍用 8 行 MMA tile。扩展版通过 `RoutedInputPair` 按路由索引直接读取，强制验证 16 行时每步可少调度 40 次 `moe_gather_rows`。12 月 11 日的启动校准同时改变了稀疏注意力、索引器与预填充，无法单独衡量这项优化。

12 月 14 日用同一模型、固定 16 行验证步做了两组[交叉对照](./m2-max-benchmark-results.md#7-单独复测-moe-原地读取上限)。独立移植版从 8 行上限改为 16 行后平均快 1.24%，但在含 #166 和 #167 的 `m2max` 上仅 2/6 轮更快，平均从 41.832 ms 增至 41.977 ms。没有观察到稳定收益。

`daff3adc` 让 Apple7/8 的解码和预填充在 9–16 行恢复 gather，保留 1–8 行直读、单行 Gate/Up 与 8 行 MMA tile。Apple9 及以上策略不变。独立实验保存在 [`codex/apple78-moe16-retest`](https://github.com/yeli19950109/splash-m2/tree/codex/apple78-moe16-retest)，`7302e0bf` 为 8 行版，`d988c081` 仅增加 16 行上限及相应测试。

---

## 5. 推测查找的续写集中度信号（llama.cpp，⏳ 待推进 · 可并行做观测）

[LookupProposals.cpp](../runtime/model/LookupProposals.cpp#L91) 的后缀自动机目前只追踪匹配后缀的最近一次出现（`recent`），不区分同一前缀在历史中的后续续写是否一致。在重复代码与工具调用场景下，相同前缀反复出现但参数各异时，盲目拉长复制链会挤占 DFlash2 的验证行预算。

- **增量设计**：参考 llama.cpp `ngram-map` 的多候选集中度思想，在现有 SAM 状态上只增量增加一个“相同后缀后续分布集中度”观测信号，**第一阶段仅记录该信号与实际接受深度的相关性，不改变选路**；验证强相关后再介入验证预算分配。
- **范围与约束**：统计严格限定在单请求内并设容量上限，覆盖恢复、回退、约束生成与停止边界；与模型权重里的 Qwen4 PLE n-gram 表完全独立。
- **验收**：用有效 tok/s、每轮产出与验证行数共同判优，不以草稿接受率单独判优。[动态验证成本](../runtime/model/StepCosts.cpp#L290) · [验证预算](../runtime/model/VerifyBudget.cpp#L117)

### 5.1 Strata 复查与 M2 Max 实测（2026-12-14）

**当前实现。** [Python 分词器](../server/tokenization.py)检查渲染后提示的末尾 4,096 个字符。发现缩进行时，为符合条件的纯文本请求生成 JSON 字符串转义、空格、`-` 和 `+` 四种写法，合计最多 8,192 个 32 位字，包含分隔符。[原生协议](../runtime/engine/Protocol.hpp)升级到 v21，前端与引擎须配套部署。

在 `--verify-rows auto` 下，[运行时](../runtime/model/Runtime.cpp)为请求单独建索引。[查找器](../runtime/model/LookupProposals.cpp)最多回看 64 个 token，变换匹配更长且能继续时才替换原文候选。两类查找分别统计接受率，候选仍须经过目标模型验证，不会写入原始提示或占用 KV 上下文。固定验证 `--verify-rows all`、受约束的请求和图像请求跳过该机制。详见[模型文档](./models.md)。

**合并验证。** 同一台 38 核 M2 Max，用 Qwen4-35B-A3B Q4_K_M、DFlash2、INT8 KV、单 lane、4K 上下文上限和 `--verify-rows auto` 测本地 HTTP 服务。A 为 `132ab0b6`，B 在 A 上合入 `97e1ad57`。按 ABBA 各自启动并预热，温度 0、seed 42，16 个计时请求均未命中提示缓存。以下为每版两次请求的均值。

| 任务 | A → B 解码 tok/s | A → B 请求总耗时（秒） | 耗时变化 |
|---|---:|---:|---:|
| 长代码写入 JSON | 126.3 → 321.1 | 4.323 → 1.978 | −54.2% |
| 短代码写入 JSON | 133.9 → 310.8 | 2.351 → 1.199 | −49.0% |
| 生成 diff | 148.5 → 182.3 | 3.887 → 3.242 | −16.6% |
| 普通写作 | 86.4 → 90.5 | 2.311 → 2.203 | −4.7% |

两个 JSON 样例各自的四次输出逐字一致。长样例两版均附带 Markdown 围栏，不能直接作为 JSON 解析。去掉围栏并忽略代码首尾空白后，两组代码内容均与输入一致。diff 两版输出不同且均达到 512 token 上限，未验证补丁能否应用。普通写作输出也有差异，样本不足以认定有稳定收益。另用 `--verify-rows all` 对照长 JSON 和 diff，两版各运行一次，两组输出均逐字一致。

**版本核对。** 比较 [7db50583 到 68d642db](https://github.com/Niko1221/Strata/compare/7db50583baa0cb355bcb156cd51651260c771546...68d642db54d4e41054f74ff09d9d173dbcaa446d) 两个本地快照的目录树，99 个文件有变化，主要涉及安装、机型与模型选择、更新和测试。整个 `engine/` 只有 CMake 版本从 0.1.78 升到 0.1.79。两版 `engine/metal` 的 Git tree 均为 `b72445cf`，`engine/src` 均为 `9867c283`。下面复查的是两版共有的机制。

#### 为什么 JSON 和 diff 有机会

原文中的换行变成 JSON 里的 `\n`，引号也会转义。补丁则在行首多了空格、`+` 或 `-`。即使正文几乎逐字照抄，分词结果也可能每行断一次。Splash 的 [LookupIndex](../runtime/model/LookupProposals.hpp#L16) 已能在原 token 序列上找最长重复后缀。加大原文查找表解决不了这种断点。

Strata [按提示末尾最多 32,768 token 建变换索引][strata-build]，只在输出显示对应格式时启用。JSON 用字符串体转义，diff 分三种行前缀，隔开各段。[选择器][strata-select]让原文在同长度时优先，原文已足够长且能填满窗口时直接返回。[连续 8 次零命中就暂停 16 轮][strata-silence]，两种格式分开计数。[通用服务入口][strata-codec]的 `STRATA_SUFFIX_SHADOW` 在 Metal 上需显式开启。

**离线筛查。** 从本机单 lane、`--verify-rows all` 的五条实际生成轨迹，在每步 anchor 之后还有至少 15 个已知输出 token 的位置，比较 Splash 原文建议和补充 Strata 变换建议后的连续正确长度。使用 Strata 的 `SuffixDrafter` 和本地 Qwen4 tokenizer 回调，变换匹配严格更长才替换，未模拟失败静默。分母是基线步数，比较窗口可重叠，无法直接换算吞吐。

| 输入与输出 | 可比较步 | 变换建议更好 / 更差 | 平均连续正确 token，最多 15 |
|---|---:|---:|---:|
| 罗马史自由写作 | 164 | 0 / 0 | 0 → 0 |
| 代码写入 JSON | 102 | 87 / 0 | 1.66 → 13.16 |
| 代码改名生成 diff | 104 | 48 / 1 | 1.55 → 5.72 |
| 原样复述代码 | 54 | 0 / 0 | 14.72 → 14.72 |
| 从零编写合并区间函数 | 93 | 0 / 0 | 0.66 → 0.66 |

#### 临时原型与设备结果

在 `388f064a` 的临时源码副本用 [decode-profile](../dev/benchmarks/decode_profile.mm#L643) 测试。A 保持原文查找。B 预先按任务给出对应的变换 token 序列，在 [proposeLookup](../runtime/model/Runtime.cpp#L3090) 线性搜索 3–64 token 后缀，严格更长才替换，原文匹配至少 12 且能填满候选时保留原文。只看提示和已提交历史及当前 anchor。保留 DFlash2、原接受率表、[树选择](../runtime/model/Runtime.cpp#L3050)与目标验证。这组数据来自预设变换的早期线性搜索原型，合入版使用独立的后缀自动机。

- M2 Max，Qwen4-35B-A3B-Uncensored Q4_K_M + DFlash2，单 lane 贪婪解码，INT8 KV、FP32 state、`--weights auto --ple-memory 233M`。两题都使用 [chat_prompts.py 第 100–148 行](../dev/benchmarks/chat_prompts.py#L100) 作为代码片段，一题原样写入 JSON 的 `content`，另一题把 `tokenizer` 参数改名为 `encoder` 并输出 unified diff。输入 476 / 481 token，输出上限 512。
- 每题每档预跑 4 步再 A–B–B–A，各臂两次取算术平均。表中吞吐为输出 token 数除以解码 wall time，含每步查找及记录 token 的耗时，**不含预填充、变换与分词、自动识别格式和 HTTP 开销**。每题仅一个样本，auto 共用进程内学习状态。

| 验证方式 | 任务 | 步数 A → B | 解码 ms A → B | tok/s A → B | 输出核对 |
|---|---|---:|---:|---:|---|
| all，8 行 | JSON | 104 → 66 | 3355 → 2176 | 144.8 → 222.4 | 末尾换行不同 |
| all，8 行 | diff | 107 → 94 | 3465 → 3076 | 147.8 → 166.5 | 512 token 一致 |
| 强制 16 行 | JSON | 89 → 37 | 3990 → 1728 | 121.8 → 281.3 | 486 token 一致 |
| 强制 16 行 | diff | 97 → 70 | 4248 → 3099 | 120.5 → 165.2 | 512 token 一致 |
| auto | JSON | 102 → 35.5 | 3411 → 1567 | 142.5 → 309.5 | 一次 B 少了末尾换行 |
| auto | diff | 107 → 81.5 | 3506 → 2867 | 146.1 → 178.6 | 一次 A 的补丁头和正文不同 |

**同输出下最有说服力的是强制 16 行的 JSON（+131%）和 diff（+37%）。** JSON 每步耗时从约 44.8 ms 增至 46.7 ms，平均产出从 5.46 增至 13.14 token，收益来自少跑 52 次目标验证。diff 在 B 的 8 行与 16 行吞吐接近，固定放宽行数未必划算。JSON 均可解析，但输入片段的首尾空白没有完全保留。diff 测到输出上限，未验证补丁能否应用。auto 下的 +117% / +22% 只作方向判断。三个对照任务只做了回放，尚无通用加速或无回退证据。

**行数口径更正。** [草稿块为 8 行，验证上限为 16 行](../runtime/metal/abi/ExecutionGeometry.h#L6)。[chooseStep](../runtime/model/Runtime.cpp#L3192) 在 all 下走 [StepCosts::block](../runtime/model/StepCosts.cpp#L239)，使用[窄档上限](../runtime/ops/LaneRows.hpp#L30)。本次实际最大验证行数分别为 8、16、16。原报告的单 lane all 普查只能代表 8 行。测 Item 4 的 9–16 行路径时加 `--step-rows 16`，另测 auto 的实际分布。

#### 后续验证

1. **JSON 回写**。扩大 Unicode、首尾空白、特殊 token 和多轮恢复的覆盖面，分别记录格式合规率与内容一致率。
2. **Diff 回写**。用真实编辑记录测完整补丁的应用率、测试通过率及每个成功任务的总时间。加入无需复制的对照组，计入分词、索引内存、TTFT 和多 lane 排队。
3. **暂不按匹配长度跳过 DFlash2。** Strata [Metal 长匹配阈值为 8][strata-defer]，条件见[窗口规则][strata-rule]。本次 diff 回放，原文匹配 ≥8 的 21 步里有 2 步首个建议就错，补充变换后为 68 步中 12 步。Splash 的 [draft 与 target 分段提交](../runtime/model/Runtime.cpp#L4469)会重叠 CPU 编码和 GPU 执行，跳过草稿还要维护[已接受位置的 ring 更新](../runtime/model/Runtime.cpp#L3282)。只有在高置信复制段验证节省的时间超过丢失分支和暴露的 CPU 成本后才值得做。

#### 其他候选的取舍

| 机制 | M2 Max 上的判断 |
|---|---|
| [GDN 分块 WY][strata-wy] | 对应 Item 8 的矩阵化方向。[显式开关][strata-wy-plan]控制 32-token 分块，`gdn_cprep2` 做三角求解，`gdn_cstate2` 合并块间状态更新和块内输出。仅后者的静态线程组数组就有 28 KiB。按 32 个值头、2048 token，U/W/log-gate/M 四个 FP32 工作区共 72.25 MiB。Strata 用 `h % hkn`，Splash [用分组整除](../runtime/metal/kernels/prefill/gdn.metal#L44)，还要适配状态布局、BF16 暂存及块尾。按旧报告占比，即使 scan 耗时减半，总预填充时间也只降约 2.7%–3.0%，未计额外开销。仅在长预填充为主时单测完整两阶段和状态误差。 |
| [MoE 不等长分块][strata-moe] | Strata v6 对同一专家的多个 16 行子块共享权重解码。Splash [已按 8/16/24/32 行选择有效片段](../runtime/metal/kernels/shared/moe_gguf_mma.metal#L142)并[共享暂存权重](../runtime/metal/kernels/common/gguf_mma_tile.h#L143)。跨 32 行继续复用只适合另测大预填充。单 lane 先保留现有 m8。 |
| [DFlash2 词表裁剪与 Q8 头][strata-head] | Splash [已有按最近 64 token 选择子词表和全词表的机制](../runtime/model/DFlashDraft.hpp#L292)。Strata 另做 Q8 重量化会改变草稿 logits，不直接移植。 |
| [多次出现取共同续写][strata-cons] | 可作为 Item 5 观测对照。对 JSON 转义与 diff 行前缀导致的断链无能为力，优先级低于增加变换候选。 |

[strata-build]: https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/src/spec/suffix_drafter.cpp#L647-L687
[strata-select]: https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/src/spec/suffix_drafter.cpp#L917-L990
[strata-silence]: https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/src/spec/suffix_drafter.cpp#L394-L429
[strata-codec]: https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/src/program/generate.cpp#L17864-L17882
[strata-defer]: https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/src/program/generate.cpp#L24770-L24788
[strata-rule]: https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/include/strata/spec/window_rule.hpp#L40-L67
[strata-wy]: https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/metal/kernels/gdn_prompt.metal#L603-L727
[strata-wy-plan]: https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/metal/src/engine/prompt_chain.inc#L165-L184
[strata-moe]: https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/metal/kernels/moe_mm.metal#L1404-L1412
[strata-head]: https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/metal/src/engine/dflash2.inc#L314-L348
[strata-cons]: https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/src/spec/suffix_drafter.cpp#L880-L915

---

## 6. 3–4 行专家有效行数的独立寄存器路径（❌ 实测否决并归档 · `exp/m2max-moe-column-3-4-rows` / `85e21579`）

针对 `GGUF_COLUMN_ROWS = 2` 到 8-row staged MMA 之间的 3–4 行区间（DFlash2 单步每层约 `6.8–11.4` 个去重专家落在 `2–4` 条路由），已在 38 核 M2 Max 上实现并对比了三种 `MOE_MMA_COLUMN_ROWS = 4` 寄存器列路径设计（`gguf-moe-benchmark 35b 30`，`q4k/q5k/q80`，表中为专家 `passes` 中位耗时）：

| 方案 | 1 行 `pooled` | 2 行 `pooled` | 4 行 `pooled` | 8 行 `pooled` | 16 行 `pooled` | 硬件表现与根因 |
|---|---:|---:|---:|---:|---:|---|
| **基线（`m2max` `67d58c5a`，`<=2` 行列路径 + `3–8` 行 MMA）** | **`0.0777 ms`** (`239 GB/s`) | `0.1875 ms` (`148 GB/s`) | **`0.2200 ms`** (`81%` col) | **`0.2867 ms`** (`44%` col) | **`0.4710 ms`** (`41%` col) | 1 行保住最高 SIMD 驻留率，3–8 行走硬件 `8×8×8` MMA |
| **方案 A：`#pragma nounroll` 无预取 `column_dot_compact4`** | `0.0785 ms` (`236 GB/s`) | `0.2083 ms` (`133 GB/s`) | `0.2812 ms` (`100%` col) | `0.3434 ms` (`87%` col) | `0.5203 ms` (`84%` col) | 避开了寄存器悬崖，但缺失 `next w` 流水预取且标量 FMA 开销过高 |
| **方案 B：精确行数展开 + 流水预取 `column_dot_exact<1..4>`** | `0.1117 ms` (`166 GB/s`) | `0.1900 ms` (`146 GB/s`) | `0.2313 ms` (`100%` col) | `0.3270 ms` (`87%` col) | `0.5287 ms` (`84%` col) | 同 PSO 内 4 行展开分支抬高全局静态寄存器水位，连带拖慢 1 行 `-31%` 带宽 |
| **方案 C：`simd_broadcast` 激活 + `hi_v[4]` 半块权重 + 流水预取** | `0.1072 ms` (`173 GB/s`) | **`0.1826 ms`** (`152 GB/s`) | `0.2275 ms` (`100%` col) | `0.3171 ms` (`87%` col) | `0.5205 ms` (`84%` col) | 三方案最快且通过全 96 组格式 `gguf-moe` 逐位测试，但 8/16 行仍慢 `+10.5%` |

### 38 核 M2 Max 硬件结论（为何不合入主分支）

1. **单间接调度 PSO 的全局静态寄存器水位法则**：Splash 的 `moe_expert_gguf_mma_m8_gate_up` 与 `_down` 通过单次间接调度（`grid = (column_tiles, live_tiles, 1)`）在同一个 `MTLComputePipelineState` 内混合执行 1–8 行专家 tile。Apple8 硬件按整个 PSO 的**最坏分支静态寄存器水位**分配线程组驻留槽位；即便方案 C 用 `simd_broadcast` 将激活压至每线程 4 个标量并将暂存权重减半为 `hi_v[4]`（8 寄存器），保留软件流水预取仍使 PSO 跨过 Apple8 驻留悬崖（连从未执行 4 行分支的 1 行步带宽也从 `239 GB/s` 跌至 `173 GB/s`）。而若拆成两次独立间接调度以隔离 PSO，每步新增 80 次内核启动与额外分组开销远超微秒级收益。
2. **Apple8 `8×8×8` `simdgroup_matrix` MMA 对 3–4 行标量 FMA 的算力压制**：即便在完全未跨越寄存器悬崖的方案 A 中，8–16 行 `pooled` 依然慢于 8-row MMA。原因在于 `accumulate<F, 1>` 仅用 **4 条 `8×8×8` 硬件矩阵指令（约 16 个矩阵周期）** 即可完成全部 `8×32×32` 乘加（配合 `RoutedInputPair` 无多余行访存），而 3–4 行标量列路径每 32 输入组需执行 **96–128 条标量 FP32 FMA（外加 32 次 `simd_broadcast`）**，算术周期超出单核 DRAM 权重传输窗口，使原本访存受限的 3–4 行 tile 转为 ALU 受限。
3. **留档说明**：方案 C 的完整逐位一致实现（`gguf_moe_test` 全 96 组量化格式与流式槽位置换 `PASS`）已独立归档至分支 `exp/m2max-moe-column-3-4-rows`（`85e21579`），`m2max` 主分支保持 `GGUF_COLUMN_ROWS = 2` 干净状态。

---

## 7. 长上下文 QSA 历史分段 Top-K（MLX-LM，⏳ 待推进 · 面向 `>= 64K` 超长上下文）

MLX-LM 的 Qwen4 索引器在较长查询批次中沿历史块分段计算分数并增量合并 Top-K。当前 Splash 仅沿查询行分批，在完整 1M 窗口（262,144 个 4-token 块）下，256 行 FP32 分数缓冲区约 **256 MiB**。[分数步长](../runtime/model/Qwen4Steps.cpp#L60) · [工作区分配](../runtime/model/Qwen4Steps.cpp#L128)

- **结合实测归因的定位修正**：16K 预填充归因显示 `block_indexer_score_sgf`（`64.9 ms`）+ `block_indexer_select`（`48.0 ms`）合计仅 `112.8 ms`（占 16K 纯 Metal 预填充的 **`0.76%`**），此时分数工作区（16K = 4,096 块 × 256 行 × 4 B = **4 MiB**）本就完全驻留在 M2 Max 的 **48 MB SLC** 内。因此分段 Top-K **在 `<= 16K–32K` 不会带来明显 TTFT 提升**，其真正收益区间是 **`>= 64K–1M` 超长上下文**（工作区突破 48 MB SLC 导致数百 MiB DRAM 往返时），实施时应对短历史直接旁路归并开销。
- **验收**：64K–256K 长提示预填充验证，保持现有同分按块号决胜规则、尾块处理和 `mask` / 块列表接口，逐行核对选中块集合与顺序，同时对比峰值显存和 TTFT。

---

## 8. GDN 预填充：PR #144 v8 对照 `1.8.0-m1` BF16 暂存（⏳ 待推进）

### 为什么放弃旧文档的“4 线程/行（MLX-LM）”

[prefill/gdn.metal](../runtime/metal/kernels/prefill/gdn.metal#L21) 当前每线程已持有 `state[4]` + `kv[4]` + prefetch 寄存器。改成 4 线程/行会让每线程状态翻倍到 32 个 float，极易在 Apple8 上触发寄存器溢出与占用率断崖，换来的仅仅是每 token 省 2 条 `simd_shuffle_xor`——性价比极低，**不建议做**。

### 实测占比与 PR #144 v8 对照思路

实测 4K / 16K 预填充归因中，`prefill_gdn_scan_vh32` 分别为 `205.1 ms`（`5.9%`）与 `782.4 ms`（`5.3%`），`prefill_gdn_prepare_vh32` 分别为 `19.6 ms`（`0.6%`）与 `73.8 ms`（`0.5%`）。`1.8.0-m1` 已通过 **BF16 暂存 Q/K/V**（`bd9a88c1`）把 GDN scan 压到了 3 TG/core；PR #144 基于 `1.7.8-m1` 提出了另一种达到 3 TG/core 的 **v8 方案**：
- 每线程负责 **2 个相邻状态行**（`Rows = 32`、`GroupsPerHead = 4`），每次加载的 `key` / `query` 同时服务两行状态，输出用 `bfloat2` 写回；配合 `Block = 8` 单缓冲（FP32 staging 约 9,280 B -> 3 TG/core）。
- [gdn_prepare_prefill_phase](../runtime/metal/kernels/prefill/gdn.metal#L206) 去掉 `thread_index == 0` 独占算 `rsqrt` 后的多余屏障（所有线程直接算 `q_inv / k_inv`），无副作用可直接拿。

### 实施建议

1. 先单独合入 `gdn_prepare` 减屏障，并在 M2 Max 上把 PR #144 v8 与 `1.8.0-m1` 的 BF16 暂存直接做 ABBA 对照（亦可试探「2 行/线程 + BF16 暂存」是否不溢寄存器）。
2. 由于 `gdn_scan` 占总预填充约 `5.3%–5.9%`，真正量级跃迁方向仍是 **chunkwise parallel（块内矩阵化走 MMA）**，而非在逐 token 递推循环里微调 SIMD 宽度。
3. 沿用旧分析判断：暂不尝试 Strata 的 scan+norm/gate 融合（跨行归约、BF16 舍入与状态捕获边界复杂）。

---

## 9. PR #144 中的低风险微优化清单（⏳ 待推进）

结合第 0 步与 `67d58c5a` 后的融合普查，以下算子单项占比均在 `< 0.5%`（`0.05–0.30 ms`/步），独立性强、冲突极少，可按需单独切片验证：

| 项 | 位置 | 内容与实测背景 |
|---|---|---|
| PLE 复用 `PreparedInput` | [Qwen4ExpTarget.cpp](../runtime/model/Qwen4ExpTarget.cpp#L239) | `ple.key` 与 `ple.value` 共享 `h.pleRows`，复用一次 `PreparedInput`（`decode_linear_gguf_prepare_f` 整步共 `0.26–0.31 ms`） |
| Draft Attention Reduce 向量化 | [draft.metal](../runtime/metal/kernels/decode/draft.metal#L477) | `draft_attention_reduce_phase` 改 `float4` 累加与 `bfloat4` 写回（当前 `0.026–0.031 ms`/步） |
| PLE Prefill 并行 Hash | [Qwen4Steps.cpp](../runtime/model/Qwen4Steps.cpp#L445) | `tokens >= 256` 时用 `dispatch_apply` 分 128 行块并行计算（门控 Apple7/8 或先测线程唤醒开销） |
| 非融合 Hyper Mix 向量化 | [hyper_connection.metal](../runtime/metal/kernels/shared/hyper_connection.metal#L464) · [HyperConnection.cpp](../runtime/ops/HyperConnection.cpp#L117) | `hyper_connection_mix_vec4`（当前 `hyper_connection_mix` + `_table16f` 解码共 `0.23–0.31 ms`/步，4K 预填充 `35.1 ms`） |
| `gguf_float` `_r8` 变体 | [gguf_float.metal](../runtime/metal/kernels/shared/gguf_float.metal#L196) · [gguf_embedding_formats.h](../runtime/metal/kernels/common/gguf_embedding_formats.h#L323) | 对比 `m2max` 现有内核内 `if (live <= 8)`：`Fragments = 1u` 将 TG `parts` 减为 1/4（当前 `gguf_float` 解码共 `0.61–0.74 ms`/步） |
| MLX 专属解码加速 | [linear_gguf_sgmatrix.metal](../runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal#L49) · [MoE.h](../runtime/metal/abi/MoE.h#L109) | 跑 MLX 4/8-bit 权重（或 DFlash2 `af4g64` 投影，当前 `1.12–1.18 ms`/步）时：引入 `DirectSpanChain` 并扩展 `moe_mma_column_format` |

---

## 10. 纯单 Token（`rows == 1`）无分组静态网格快路径（⏳ 待推进 · 仅限离线评测）

将旧文档的第 2 项（短批次融合选路+分组）与第 3 项（低复用直接计算）收敛为一个更精准的结论：

- **注意生产环境边界**：Splash 的生产服务端 `splash serve` 在引擎内存审计（[MemoryAudit.cpp](../runtime/engine/MemoryAudit.cpp#L51)）中强制要求加载 `draft/` 草稿模型，因此线上单请求解码实为 DFlash2 树验证（单 lane 的 `all` 常规步为 8 行，`auto` 动态选行），只有 `decode-profile --plain 1` 等离线评测工具才会持续运行 `rows == 1`，优先级低于第 5–9 项。
- **只做 `rows == 1` 静态快路径**：单行输入选 8 个路由专家必然互不相同（复用率恒为 1），加上 1 个共享专家共 9 个独立槽位。在专家全常驻且 `rows == 1` 时，直接按静态网格 `(columns, 9, 1)` 调度 Gate/Up 和 Down（按 `selectedExperts[slot]` 索引权重、直接读原输入、按原槽合并），一步消除分组与间接 dispatch（2K Plain 普查中 `moe_group_routes` + `moe_route_select` 约 `0.4–0.5 ms`）。
- **绝不泛化到多行低复用动态选路**：在 DFlash2 验证（`rows >= 4`）下，单步每层平均激活 `18–31` 个去重专家承接 `64–128` 条路由（专家复用率 >2×–4×），跳过分组会让权重访存翻倍并引发未验证空行的空闲 TG 损耗。

---

## 明确暂缓或不采纳项（避坑记录）

| 项目 | 来源 | 暂缓 / 拒绝原因（含 38 核 M2 Max 实测结论） |
|---|---|---|
| **3–4 行专家独立寄存器列路径（`MOE_MMA_COLUMN_ROWS = 4`）** | Strata、llama.cpp | **38 核 M2 Max 实测否决并归档（`exp/m2max-moe-column-3-4-rows` / `85e21579`）**：① 同间接调度 PSO 内引入 4 行流水寄存器路径会抬高整个 `m8` PSO 的静态寄存器水位（1 行带宽从 `239` 跌至 `166–173 GB/s`）；② Apple8 `8×8×8` `simdgroup_matrix` MMA（4 条矩阵指令）在 3–4 行上快于 96–128 条标量 FP32 FMA，8/16 行 `pooled` 实测慢 `+10.5%` |
| **MMA Prefill `kStride = kStep + 4`（18 word）** | PR #144 | **38 核 M2 Max 实测否决**：`18 * 7 + 2,3 = 128, 129 ≡ 0, 1 (mod 32)` 在 `mma_group` 全部 32 lane 上产生 2-way threadgroup bank conflict，4K 预填充退化 **`+105 ms`**（`q4k`/`q6k`/`moe_m32` 普慢 4%–7%）；必须保持 `kStride = kStep + 8`（20 word） |
| **`kMmaNarrowNPrefillTiers` / `kMmaShortKPrefillTiers`** | PR #144 | **38 核 M2 Max 实测否决**：`N = 256`（`hyper.down`）在 2048 行取消 Split-K 后 `grid = 128`，在 32 核 M1 Max 为 `4.00` 整波，但在 **38 核 M2 Max** 为 `128 / 38 = 3.37` 波，尾波闲置导致 4K 预填充退化 **`+37.6 ms`** |
| **`indexer_select_row<1024>` 局部 `vals[8]` 缓存** | PR #144 衍生尝试 | **16K 普查实测否决**：1024 线程 TG 中对局部数组做动态循环下标访问触发编译器栈溢出（`alloca` spill），16K `block_indexer_select_tree` 每次调用反慢 `+1.2 us` |
| **通用短批次融合 Top-K 与分组** | Strata | ① Qwen4 `SharedGate`（[moe.metal](../runtime/metal/kernels/shared/moe.metal#L62)）依赖 256 线程固定归约序，改成 1 simdgroup/行会改变舍入；② `rows = 8..16` 强塞单 TG 丧失跨行并行度反而变慢；③ 叠加 `verified`/`streamed` 维护复杂；④ 整模型收益上限仅 ~0.1–0.3 ms |
| **GDN 4 线程/行** | MLX-LM | 每线程状态翻倍至 32 float，Apple8 易发生寄存器溢出与占用率断崖，收益远不抵风险 |
| **`requantizeAf8ToAf4 = true`** | PR #144 | 静默把 MLX 8-bit 权重有损重压缩为 4-bit，属于精度换速度（维护者已明确否决默认开启） |
| **全量 mmap + 后台 PLE 预热线程** | PR #144 | 在 >=48 GB Mac 上无视 `--ple-memory` 将整个 PLE 文件读入 page cache，与权重和 KV Cache 争内存 |
| **`StepCosts` 硬编码魔数** | PR #144 | `setRisingRowAddon(0.0, 8, 5.0, 6, 8192, 0.0)` 与 `observeContext` 过滤阈值针对单台 M1 Max + MLX 4-bit 拟合，不适配 38 核 M2 Max（尤其叠加 `AneMixer` 后） |
| **MoE `m8k2` K 维 2 分区** | PR #144 | 改变 K 累加顺序、TG stage 翻倍且与 `split` 互斥；`m2max` 已有逐位一致的 per-tile `PairedLanes`，仅在实测明确落后时再考虑 |
| **已被 `1.8.0-m1` 覆盖的 PR #144 改动** | PR #144 | `gguf_staged.h` AF8G 直接 FMA、`moe_combine_vec4`（1.8 已有更宽 `moe_combine_vec`）、无条件去掉 `step.decode` 的 `defersCombine`（破坏 1.8 多步 prefill 安全保护）、`kSelectBits = 8`（破坏 1.8 分片选择） |

---

## 验证与基准方案

每次只引入一个切片变量，固定权重、KV 格式、上下文、温度、缓存与编译选项。

### 采集融合命令归因与专家直方图

> **注意**：`--census on` 与 `--experts on` 会注入 `snapshotEvery` 事件步，若同时开启 `--ple-memory 233M` 流式 PLE，事件步会落在流式读取的 `hostBeside` 区间内触发校验拒绝。在 64 GiB 机器上采集普查时应省略 `--ple-memory 233M` 让 PLE 常驻内存（同时消除 SSD 抖动）；常规无普查基准或 `splash serve` 则正常使用流式 PLE。

```bash
make -j8 all build/engine-tests/gguf-moe-benchmark build/engine-tests/decode-profile

chat_args=$(.venv/bin/python -m dev.benchmarks.chat_prompts decode-profile \
  "$MODEL_ROOT" build/engine-tests/profile-chat.txt)

# 1. Plain 1-token 融合归因
build/engine-tests/decode-profile build/splash.metallib "$MODEL_ROOT" \
  $chat_args --widths 1 --warmups on --warmup-widths 1 --plain 1 --census on --attribute off \
  --prompt-tokens 2048 --cycles 64 --kv-format int8 --weights auto

# 2. DFlash2 单 lane 固定 8 行草稿块。另加 --step-rows 16 可单测 16 行。
build/engine-tests/decode-profile build/splash.metallib "$MODEL_ROOT" \
  $chat_args --widths 1 --warmups on --warmup-widths 1 --census on --attribute off \
  --prompt-tokens 2048 --cycles 40 --kv-format int8 --weights auto --verify-rows all

build/engine-tests/decode-profile build/splash.metallib "$MODEL_ROOT" \
  $chat_args --widths 1 --warmups on --warmup-widths 1 --census on --attribute off \
  --prompt-tokens 16384 --cycles 40 --kv-format int8 --weights auto --verify-rows all
```

### 微基准与端到端对照

| 层次 | 负载与指标 | 源码入口 |
|---|---|---|
| 专家微基准 | 随机与集中复用各测 1/2/4/8/16/32 行（补测 3、4 行与跨块尾），覆盖 GGUF（`q4k`/`q6k`/`iq4xs`）与 MLX（`af4g64`） | [gguf-moe-benchmark](../dev/benchmarks/gguf_moe_benchmark.mm#L1) |
| 融合 Profile | `decode-profile` A–B–B–A 交替，分别报告 prefill、decode GPU 中位数、wall ms/tok 与 tok/cycle | [decode-profile](../dev/benchmarks/decode_profile.mm#L1) |
| 真实服务吞吐 | 用 `splash serve` 做对称交叉测试（同时覆盖默认 `--verify-rows auto` 与固定轨迹 `--verify-rows all`，含 512–16K 预填充与长上下文端到端），区分“每步更快”与“草稿接受率差异” | [HTTP 指标](../server/metrics.py#L390) · [实测报告](./m2-max-benchmark-results.md) |

### 正确性与采用条件

- **正确性测试**：每个切片须通过 `python3 dev/tools/check_architecture.py`、全部 C++/Metal 引擎测试（重点 `gguf-moe`、`gguf-projection`、`qwen4-kernels`、`q8-flash-attention`、`execution-plans`、`linear-plan`、`kernel-selection`），并确保 Apple9–11 golden 零改动。[专家回归](../dev/tests/engine/gguf_moe_test.mm#L1640) · [Qwen4 内核测试](../dev/tests/engine/qwen4_kernels_test.mm) · [GDN 测试](../dev/tests/engine/gdn_metal_test.mm)
- **数值与精度**：保持累加顺序的改动要求逐位一致；改变归约序（如 GDN 或 3–4 行路径）须单列误差分布确认无退化；禁止任何静默降精度路径。
- **性能准入**：对称交叉测量可重复稳定正收益、静默 GPU 基线下无主要场景回退（短/长上下文、预填充与解码单步耗时），才默认启用；否则保留基线并回退。
