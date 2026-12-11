# Apple M2 Max 推理优化移植与演进分析

2026-12-11 · Apple M2 Max (38-core Apple8) · Qwen4-35B-A3B · Splash `m2max`

**先用 `--census on --experts on` 拿到融合命令内的真实耗时占比与专家行数直方图，再按工作负载分轨推进，而非按单一线性顺序盲排。** 在 `m2max` 前期底座（`1.8.0-m1`、MoE `narrow()` 8 行直读、列分块优化及默认 gates-only ANE Mixer）之上，**第 0–4 项现已完成实测筛选与合入（`67d58c5a`）**，完整端到端与内核对比见 [真实模型基准测试报告](./m2-max-benchmark-results.md)：

- **长上下文与预填充轨**：已完成 **Sparse Attention INT8 KV + Query 暂存**（Item 1，该内核解码 `-18.5%` ~ `-19.9%`、4K 预填充 `-11.4%`）、**Block Indexer XOR Swizzle + 零分 SIMD 归约**（Item 2，16K `score_tree` `-19.5%`）与 **MMA Prefill 128 线程 Split-K Staging**（Item 3，保留 `SplitStage = true`，经硬件归因剔除两项 38 核负收益改动）；后续面向超长上下文（`>= 64K`）推进 **QSA 历史分段 Top-K**（Item 7）及 **GDN Prefill v8 对照实测**（Item 8）。
- **DFlash2 正常服务轨**：已将 Apple7/8 MMA `narrow()` 原地直读放宽至 **`16` 行**（Item 4，16-row 单步耗时下降 `-7.4%` ~ `-8.5%`，单 lane 验证阶段 `moe_gather_rows` 清零）。已对 **3–4 行独立寄存器列路径**（Item 6）完成三种寄存器架构实现与微基准实测：受 Apple8 单间接调度 PSO 静态寄存器高水位悬崖与 `8×8×8` 硬件 `simdgroup_matrix` MMA 指令吞吐优势双重制约，3–4 行标量列路径在 8–16 行 `pooled` 验证下慢于 8-row MMA 约 `10.5%`，已通过全 96 组格式逐位测试并归档至独立分支 `exp/m2max-moe-column-3-4-rows`（`85e21579`），保持 `m2max` 主分支干净；后续 CPU 侧可推进 **查找续写集中度观测**（Item 5）与低风险微优化（Item 9）。
- **纯单 token 解码轨**：在离线评测场景下可按需评估 **`rows == 1` 无分组静态网格快路径**（Item 10）。

本文基于源码对比与 38 核 M2 Max 硬件实测持续演进；所有新增内核与校准参数严格门控在 Apple7/8，保持 Apple9+ 执行计划零变更。

## 源码快照与 `m2max` 当前基线

| 来源 | 分支 / 固定提交 | 代码入口 / 链接 |
|---|---|---|
| Splash (`m2max`) | `m2max` / `67d58c5a`（前序 `1a0a4528`，底座 `1.8.0-m1` / `e9a0d815`） | [MoE 调度](../runtime/ops/MoE.cpp) · [内核校准](../runtime/ops/KernelCalibration.hpp) · [基准报告](./m2-max-benchmark-results.md) |
| Splash PR #144 | `perf/apple7-m1-qwen4-kernels` / `159d7a1a`（底座 `1.7.8-m1`） | [paperniuk/splash#144](https://github.com/paperniuk/splash/pull/144) |
| Strata | `main` / [7db50583](https://github.com/Niko1221/Strata/tree/7db50583baa0cb355bcb156cd51651260c771546) | `reference-only/Strata/engine/metal/` |
| llama.cpp | `master` / [d521ac52](https://github.com/ggml-org/llama.cpp/tree/d521ac526c4ab4e6669b1ef66a8903282e026e21) | `reference-only/llama.cpp/ggml/src/ggml-metal/` |
| MLX-LM | `main` / [3c5fda5c](https://github.com/ml-explore/mlx-lm/tree/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca) | `reference-only/mlx-lm/mlx_lm/` |

Splash 相对链接以当前 `m2max` (`67d58c5a`) 为准。三个外部参考仓库为深度 1 克隆；MLX-LM 分析止于该仓库可见的 Python 调度与内嵌 Metal 源码（`mx.gather_qmm` 位于 MLX 核心库）。

### `m2max` 已落地能力（相对 `1.8.0-m1`）

1. **列投影与 Hyper-Connection 优化**（`ec0a7e02`）：`kApple7ColumnLaw`（`bits16PerCore = 120`、`partitionInputs = 512`、`maximumSplits = 8`）；`column_dot_live` 单行特化；`project_hyper_mix` 改为每流一 simdgroup、仅 1 次屏障；`hyper_norm_quarter_mma_row` 寄存器驻留两趟 staged norm（8 屏障降为 5 屏障）；`gguf_float` `live <= 8` 单 fragment 快路径。[内核校准](../runtime/ops/KernelCalibration.hpp#L626) · [Hyper-Connection](../runtime/metal/kernels/shared/hyper_connection.metal#L209) · [Float 投影](../runtime/metal/kernels/shared/gguf_float.metal#L138)
2. **MoE 8→16 行原地直读与单行成对分担**（`4dc37fdc` ~ `ec0a7e02`、`67d58c5a`）：复用 Splash `MoePlan::narrow()` 机制，独立绑定 `grouped_routes` 至 `buffer(12)` 并在 `moe_mma_inputs` 与列路径按实际路由行原地直读输入；`67d58c5a` 进一步将 Apple7/8 `moe.narrowRows` 放宽至 `16`，完整覆盖单 lane DFlash2 验证步并彻底消除 1–16 行验证阶段的 `moe_gather_rows`；宽 GPU（`cores >= 24`）对 1–2 行步中的 1 行专家 tile 启用 `PairedLanes` 保持逐位一致。[MoE 计划](../runtime/ops/MoE.hpp#L453) · [MMA 入口](../runtime/metal/kernels/shared/moe_gguf_mma.metal#L30)
3. **Prefill ANE Offload**（`609cd077`、`1a0a4528`）：合入 `ops::AneMixer`，默认在 `m2max` 开启 gates-only 模式将 GDN / Attention 门控投影卸载至 FP16 ANE。[ANE Mixer](../runtime/ops/AneMixer.cpp#L115)
4. **Sparse Attention INT8 KV 暂存、Block Indexer 优化与 Split-K 128 线程暂存**（`67d58c5a`）：为 INT8 KV 稀疏注意力启用 Query 分块暂存与 32-token `K/V/scale` 协作暂存（省 1 次屏障与 8× 重复读 K）；为 Apple7/8 Block Indexer 加入 16-byte XOR Swizzle 与首轮零桶 `simd_sum` 归约；为 Split-K 预填充启用 128 线程 `stage_half_group` 减半寄存器负载。[Sparse Attention](../runtime/metal/kernels/common/sparse_attention_sgf.h) · [Block Indexer](../runtime/metal/kernels/shared/block_indexer.metal) · [MMA Tile](../runtime/metal/kernels/common/gguf_mma_tile.h)

**累计真实模型表现（38 核 M2 Max，`Qwen4-35B-A3B Q4_K_M` + `DFlash2`，`--kv-format int8 --weights auto`，六轮 A–B–C–C–B–A 对称交叉）**：
- **预填充**：`512`–`16384` 上下文较 `1.8.0-m1` 全面提速 **`+8.26%` ~ `+10.53%`**（其中 `67d58c5a` 在 `16K` 下较 `1a0a4528` 再快 **`+3.02%` ~ `+3.86%`**，单次 16K 请求省约 `1.36 s` TTFT）。
- **16-row 验证单步耗时**：启动实测从 `42.02 ms`（`1.8.0-m1`）/ `42.52 ms`（`1a0a4528`）降至 **`38.15–40.30 ms`（中位 `38.92 ms`，`-7.4%` ~ `-8.5%`）**。
- **固定轨迹（`--verify-rows all`）端到端**：`~4K + 256` 总耗时较 `1.8.0-m1` 快 **`+13.21%`**（较 `1a0a4528` 快 **`+1.45%`**，解码吞吐 `80.73 tok/s`）；`~16K + 256` 总耗时较 `1.8.0-m1` 快 **`+7.50%`**（较 `1a0a4528` 快 **`+3.36%`**，16K 解码单步快 **`+1.50%`**）。默认 `--verify-rows auto` 下 `~4K + 256` 与 `~16K + 256` 总耗时亦分别较 `1.8.0-m1` 快 **`+9.89%`** 与 **`+7.81%`**。

## 分轨演进总表

| 优先级 | 状态 | 轨道 | 候选 | 来源 | 实测结果 / 预期可观察变化 | 主要风险与边界 |
|---|---|---|---|---|---|---|
| **0** | ✅ 已完成 | 前置归因 | `decode-profile --census on --experts on` | Splash 内置 | 已完成 2K/16K Plain 与 DFlash2 普查、专家直方图及 4K/16K 预填充归因 | 采集 `--census/--experts` 时需常驻 PLE（避免与流式 `hostBeside` 冲突） |
| **1** | ✅ 已完成 (`67d58c5a`) | 长上下文 / Prefill | Sparse Attention INT8 KV + Query 暂存 | PR #144 | **解码该内核 `-18.5%` ~ `-19.9%`**（16K: `2.162→1.738 ms`），**4K 预填充 `-11.4%`** | 已兼容 `SplashKvNvfp4` 并修复 `kValStride=36` 4 字节对齐读取 |
| **2** | ✅ 已完成 (`67d58c5a`) | 长上下文 / Prefill | Block Indexer XOR Swizzle + 零分 SIMD 归约 | PR #144 | **16K `score_tree_sgf` `-19.5%`**（`0.174→0.140 ms`）；保留 `kSelectBits=11` | 已剔除 1024 线程下触发动态下标栈溢出的 `vals[8]` 局部缓存 |
| **3** | ✅ 部分采用 (`67d58c5a`) | 长上下文 / Prefill | MMA Prefill 128 线程 Split-K Staging | PR #144 | **保留 `SplitStage=true`**（`split_bf16/bf16` 比值改善）；剔除两项退化子改动 | `kStride=kStep+4`（2-way bank conflict）与窄 N 分档（38 核尾波）实测退化已回退 |
| **4** | ✅ 已完成 (`67d58c5a`) | DFlash2 服务 | 放宽 Apple7/8 MMA `narrow()` 至 `16` 行 | Splash `narrow()` + PR #144 | **16-row 单步 `-7.4%` ~ `-8.5%`**（中位 `38.92 ms`），单 lane 解码 `moe_gather_rows` 清零 | 多 lane `17–32` 行免 gather 收益面窄，留作多并发可选扩展 |
| **5** | ⏳ 待推进 | DFlash2 服务 | 查找候选续写集中度信号（CPU 观测先行） | llama.cpp | 抑制发散前缀的无效复制链，把验证预算留给 DFlash2 | 纯 CPU、可并行实施；用有效 tok/s 而非接受率判优 |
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
   - 基线 1-lane 预热步长阶梯为 `1-1: 19.02 ms`、`2-2: 22.89 ms`、`3-3: 24.98 ms`、`4-8: 30.86 ms`、`9-9: 36.13 ms`、**`10-16: 42.66 ms`**（`>8` 行因回退 `moe_gather_rows` 出现显著跳变；合入 Item 4 后降至 **`39.51–39.82 ms`**）。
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

## 4. 放宽 Apple7/8 MMA `narrow()` 原地直读上限（✅ 已完成 · `67d58c5a`）

Apple7/8 的 MMA `RoutedInputPair`（[moe_gguf_mma.metal](../runtime/metal/kernels/shared/moe_gguf_mma.metal#L15)）按 8-row tile 内实际路由行精准索引，不存在 Apple9 Staged `narrow()` 在 9–16 行时整块乘 16 行的冗余计算。

- **已落地修改**：在 [KernelCalibration.hpp](../runtime/ops/KernelCalibration.hpp) 将 Apple7/8 的 `moe.narrowRows` 从 `8` 提升至 `kApple10MoeNarrowRows`（`MOE_NARROW_ROWS = 16`），同步更新 [execution_plans_test.cc](../dev/tests/engine/execution_plans_test.cc)（顺带修复此前 `m2max` 在该测试上的遗留断言）、[kernel_selection_test.cc](../dev/tests/engine/kernel_selection_test.cc) 与 [kernel_selection_golden.txt](../dev/tests/engine/kernel_selection_golden.txt)（非 Apple7/8 改动行数为 `0`）。
- **实测收益**：
  - 单 lane `10-16 rows` 预热阶梯耗时从 `42.66 ms` 降至 **`39.51–39.82 ms`（`-6.7%` ~ `-7.4%`）**；
  - `splash serve` 真实模型启动校验的 16-row 单步耗时从 `42.52 ms`（`1a0a4528`）/ `42.02 ms`（`1.8.0-m1`）降至 **`38.15–40.30 ms`（中位 `38.92 ms`，`-7.4%` ~ `-8.5%`）**；
  - 单 lane DFlash2 解码与验证阶段 `moe_gather_rows` 调度次数彻底降为 **`0`**，`gguf-moe` 全格式（含流式专家槽位置换与 `bitwise`）回归全部通过。
- **可选后续**：多并发（2–4 lanes）下 `17–32` 行验证步同样运行在 `tileRows() == 8` 上，若后续重点优化多并发投机吞吐，可再单独评估将多 lane 上限从 `16` 推至 `32`。

---

## 5. 推测查找的续写集中度信号（llama.cpp，⏳ 待推进 · 可并行做观测）

[LookupProposals.cpp](../runtime/model/LookupProposals.cpp#L91) 的后缀自动机目前只追踪匹配后缀的最近一次出现（`recent`），不区分同一前缀在历史中的后续续写是否一致。在重复代码与工具调用场景下，相同前缀反复出现但参数各异时，盲目拉长复制链会挤占 DFlash2 的验证行预算。

- **增量设计**：参考 llama.cpp `ngram-map` 的多候选集中度思想，在现有 SAM 状态上只增量增加一个“相同后缀后续分布集中度”观测信号，**第一阶段仅记录该信号与实际接受深度的相关性，不改变选路**；验证强相关后再介入验证预算分配。
- **范围与约束**：统计严格限定在单请求内并设容量上限，覆盖恢复、回退、约束生成与停止边界；与模型权重里的 Qwen4 PLE n-gram 表完全独立。
- **验收**：用有效 tok/s、每轮产出与验证行数共同判优，不以草稿接受率单独判优。[动态验证成本](../runtime/model/StepCosts.cpp#L290) · [验证预算](../runtime/model/VerifyBudget.cpp#L117)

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

- **注意生产环境边界**：Splash 的生产服务端 `splash serve` 在引擎内存审计（[MemoryAudit.cpp](../runtime/engine/MemoryAudit.cpp#L51)）中强制要求加载 `draft/` 草稿模型，因此线上单请求解码实为 DFlash2 树验证（8–16 行/步），只有 `decode-profile --plain 1` 等离线评测工具才会持续运行 `rows == 1`，优先级低于第 5–9 项。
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

# 2. DFlash2 固定完整草稿树服务（短/长上下文 + 融合普查）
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
