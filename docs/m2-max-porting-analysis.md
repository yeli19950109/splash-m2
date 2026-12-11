# Apple M2 Max 推理优化移植与演进分析

2026-12-11 · Apple M2 Max (38-core Apple8) · Qwen4-35B-A3B · Splash `m2max`

**先用 `--census on --experts on` 拿到融合命令内的真实耗时占比与专家行数直方图，再按工作负载分轨推进，而非按单一线性顺序盲排。** 在当前 `m2max`（已合入 `1.8.0-m1`、MoE `narrow()` 8 行直读、列分块优化及默认 gates-only ANE Mixer）的基础上：

- **长上下文与预填充轨**：优先移植 PR #144 的 **Sparse Attention INT8 KV + Query 暂存** 与 **Block Indexer swizzle / 零分 SIMD 归约**，其次做 **MMA Prefill 128 线程 Split-K Staging**、**QSA 历史分段 Top-K**（兼顾显存与 M2 Max 48 MB SLC 驻留）以及 **GDN Prefill v8 与 `1.8.0-m1` BF16 暂存对照实测**。
- **DFlash2 正常服务轨**：将已落地的 MMA `narrow()` 直读从 `rows <= 8` 评估放宽至 `16` 行乃至 `tileRows() == 8` 全覆盖；按真实路由直方图决定是否补 **3–4 行独立寄存器列路径**；CPU 侧可并行启动 **查找续写集中度观测** 与低风险微优化。
- **纯单 token 解码轨**：用 **`rows == 1` 无分组静态网格快路径** 替代通用多行直接计算和短批次融合选路+分组。

本文基于源码对比与硬件约束推导；除已有提交记录的实测数据外，候选收益、显存峰值及能耗均以实测为准。

## 源码快照与 `m2max` 当前基线

| 来源 | 分支 / 固定提交 | 本地入口 / 链接 |
|---|---|---|
| Splash (`m2max`) | `m2max` / `1a0a4528`（底座 `1.8.0-m1` / `e9a0d815`） | [MoE 调度](../runtime/ops/MoE.cpp) · [内核校准](../runtime/ops/KernelCalibration.hpp) |
| Splash PR #144 | `perf/apple7-m1-qwen4-kernels` / `159d7a1a`（底座 `1.7.8-m1`） | [paperniuk/splash#144](https://github.com/paperniuk/splash/pull/144) |
| Strata | `main` / [7db50583](https://github.com/Niko1221/Strata/tree/7db50583baa0cb355bcb156cd51651260c771546) | `reference-only/Strata/engine/metal/` |
| llama.cpp | `master` / [d521ac52](https://github.com/ggml-org/llama.cpp/tree/d521ac526c4ab4e6669b1ef66a8903282e026e21) | `reference-only/llama.cpp/ggml/src/ggml-metal/` |
| MLX-LM | `main` / [3c5fda5c](https://github.com/ml-explore/mlx-lm/tree/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca) | `reference-only/mlx-lm/mlx_lm/` |

Splash 相对链接行号以当前 `m2max` (`1a0a4528`) 为准。三个外部参考仓库为深度 1 克隆；MLX-LM 分析止于该仓库可见的 Python 调度与内嵌 Metal 源码（`mx.gather_qmm` 位于 MLX 核心库）。

### `m2max` 已落地能力（相对 `1.8.0-m1`）

旧版分析基于 `46589146`，以下优化现已合并到当前 `m2max`：

1. **列投影与 Hyper-Connection 优化**（`ec0a7e02`）：`kApple7ColumnLaw`（`bits16PerCore = 120`、`partitionInputs = 512`、`maximumSplits = 8`）；`column_dot_live` 单行特化；`project_hyper_mix` 改为每流一 simdgroup、仅 1 次屏障；`hyper_norm_quarter_mma_row` 寄存器驻留两趟 staged norm（8 屏障降为 5 屏障）；`gguf_float` `live <= 8` 单 fragment 快路径。[内核校准](../runtime/ops/KernelCalibration.hpp#L626) · [Hyper-Connection](../runtime/metal/kernels/shared/hyper_connection.metal#L209) · [Float 投影](../runtime/metal/kernels/shared/gguf_float.metal#L138)
2. **MoE 8 行原地直读与单行成对分担**（`4dc37fdc` ~ `ec0a7e02`）：已复用 Splash 原有 `MoePlan::narrow()` 机制，将 Apple7/8 8-row MMA tile 的 `narrowRows` 设为 `8`，独立绑定 `grouped_routes` 至 `buffer(12)` 并在 `moe_mma_inputs` 与列路径原地索引原输入，跳过 `moe_gather_rows`；宽 GPU（`cores >= 24`）对 1–2 行步中的 1 行专家 tile 启用 `PairedLanes` 保持逐位一致。[MoE 计划](../runtime/ops/MoE.hpp#L453) · [MMA 入口](../runtime/metal/kernels/shared/moe_gguf_mma.metal#L30)
3. **Prefill ANE Offload**（`609cd077`、`1a0a4528`）：合入 `ops::AneMixer`，默认在 `m2max` 开启 gates-only 模式将 GDN / Attention 门控投影卸载至 ANE。[ANE Mixer](../runtime/ops/AneMixer.cpp#L115)

在 38 核 M2 Max（Qwen4-35B-A3B Q4_K_M）上，`ec0a7e02` 已将 plain 单 token 吞吐从 `53.21` 提升至 `61.52 tok/s`（`+15.6%` vs `m1`），DFlash2 从 `66.54` 提升至 `74.99 tok/s`（`+5.5%` vs `m1`）。单 token 整步约 16 ms，此时任何只省几十次小内核调度的改动（上限 ~0.1–0.4 ms）都必须先经 `--census on` 核实占比，再决定是否投入。

## 分轨演进总表

| 优先级 | 轨道 | 候选 | 来源 | 预期可观察变化 | 主要风险与边界 |
|---|---|---|---|---|---|
| **0** | 前置归因 | `decode-profile --census on --experts on` | Splash 内置 | 融合命令内各 pipeline 真实耗时 + 每专家行数直方图 | 无代码风险；决定后续所有项的实际 ROI |
| **1** | 长上下文 / Prefill | Sparse Attention INT8 KV + Query 暂存 | PR #144 | 消除 `G` 个 simdgroup 8× 重复读 K 与页表，省 1 次屏障 | 需适配 `1.8.0-m1` 的 `SplashKvNvfp4` 与 `SplashKvFormat` |
| **2** | 长上下文 / Prefill | Block Indexer XOR Swizzle + 零分 SIMD 归约 | PR #144 | 降 bank conflict、消除 ReLU 后大量零分的原子争用 | **禁止**照搬 `kSelectBits=8`，须保持 `1.8.0-m1` 分片选择不变量 |
| **3** | 长上下文 / Prefill | MMA Prefill 128 线程 Split-K Staging + 窄 N/短 K 档位 | PR #144 | `kStride = kStep + 4` + 减半 payload 寄存器，抬升 prefill 占用率 | 需验证 GGUF（Q4_K/Q6_K/IQ4_XS）与 MLX 在 M2 Max 上无回退 |
| **4** | DFlash2 服务 | 放宽 Apple7/8 MMA `narrow()` 至 `16` 行 / `tileRows() == 8` | Splash `narrow()` + PR #144 | 9–16（乃至 ≤32）行验证步也跳过 `moe_gather_rows` | 改动极小；需确认工作区与流式专家别名安全 |
| **5** | DFlash2 服务 | 查找候选续写集中度信号（CPU 观测先行） | llama.cpp | 抑制发散前缀的无效复制链，把验证预算留给 DFlash2 | 纯 CPU、可并行实施；用有效 tok/s 而非接受率判优 |
| **6** | DFlash2 服务 | 3–4 行专家独立寄存器列路径 | Strata、llama.cpp | 填补 `GGUF_COLUMN_ROWS = 2` 到 8-row MMA 的断层 | Apple8 寄存器悬崖风险；须按 `--experts on` 频率决定并严格隔离模板 |
| **7** | 长上下文 / Prefill | QSA 历史分段 Top-K | MLX-LM | 长提示分数工作区从 ~256 MiB 压至 ~4 MiB，**留在 48 MB SLC 内** | 归并内核须足够轻，避免抵消 SLC 命中带来的 TTFT 收益 |
| **8** | 长上下文 / Prefill | GDN Prefill v8（2 行/线程）对比 `1.8.0-m1` BF16 暂存 | PR #144 | 复用 K/Q 读取 + `bfloat2` 写回；`gdn_prepare` 少 1 屏障 | 须与 `1.8.0-m1` BF16 暂存直接对测；真正量级提升需 chunkwise MMA |
| **9** | 低风险微优化 | `ple.key/value` 复用 `PreparedInput`、`draft` vec4、`dispatch_apply`、`hyper_mix_vec4`、`gguf_float` `_r8`、MLX `DirectSpanChain` | PR #144 | 逐项小幅消减访存、调度与 TG 占用 | 逐项独立验证，确保不改变 Apple9+ 行为 |
| **10** | 纯单 token | `rows == 1` 无分组静态网格快路径 | llama.cpp、MLX-LM | 单行直接 `(columns, 9, 1)`，一次省掉分组、gather 和间接调度 | 仅限 `rows == 1`；绝不泛化到多行验证（否则损失 >2× 专家复用） |

> **选择条件应跟工作量走。** 硬件差异放在 `KernelCalibration`，工作量差异由有效路由数、每专家行数、网格占用率与缓存布局决定，不按模型名或单一量化名硬编码整条路径。同时遵守上游分支契约：**所有新增路径必须门控在 Apple7/8，不改变 Apple9+ 的 kernel-selection golden 与行为。**

---

## 0. 前置基线归因（`--census on --experts on`）

[decode_profile.mm](../dev/benchmarks/decode_profile.mm#L26) 已内置 `--census on`，可在**单个融合命令内**按 pipeline 统计背靠背耗时，避开逐内核回放改变提交边界的失真问题；配合 `--experts on` 可拿到每层不同专家数与路由复用分布。[参数说明](../dev/benchmarks/decode_profile.mm#L40)

在改动任何新算子前，先分别采集三类工作负载的基线归因：
1. **Plain 1-token**（`--plain 1 --widths 1`）：确认权重解量化、Hyper-Connection、Router 与 MoE 调度的真实占比。
2. **DFlash2 正常服务**（短上下文 2K + 长上下文 16K/64K）：重点统计 MoE 每专家分块落在 `1 / 2 / 3 / 4 / 5–8 / >8` 行的比例，以及 QSA / Block Indexer 在长上下文的占比。
3. **长提示 Prefill**（4K / 16K，分别开/关 `AneMixer`）：核实线性投影、GDN scan、Block Indexer 和 Sparse Attention 的各自占比。

---

## 1. Sparse Attention INT8 KV + Query 暂存（PR #144，高优先）

### 瓶颈与思路

当前 Apple7/8 的 [sparse_attention_sgf.h](../runtime/metal/kernels/common/sparse_attention_sgf.h#L176) 只把转置后的 `V` 暂存到 threadgroup 内存，而 `G` 个 simdgroup（Qwen4 中 `G = 8`）各自独立查页表并从 device 内存重复读取同一批 32 个 token 的 `K` 与量化缩放因子；同时全部 4 组 query 块常驻寄存器，推高寄存器占用。

PR #144 对 `CacheElement == int8_t` 做了三项协同改动：
1. **Query 分块暂存**：将 `kStagedQueryBlocks = 1`（4 块中的 1 块）放入 `scratch.query_stage`，缓解寄存器压力。
2. **KV 协作暂存（`sparse_gather_kv`）**：每 32-token 步由全部 `32 * G` 线程一次性把转置 `V`、token-major `INT8 K` 及 `key_scales / value_scales` 搬入 threadgroup 内存，彻底消除 8× 重复 device 读 K 和页表查询，并减少 1 次屏障。
3. **防 Bank Conflict Padding**：`kValStride = 36`、`kKeyStride = 260`，总 `SparseScratch` 仍通过 `static_assert(<= 32768u)` 检查。

### 在当前 `m2max` 落地注意事项

- 当前 `1.8.0-m1` 的 [sparse_attention_sgf.h](../runtime/metal/kernels/common/sparse_attention_sgf.h#L23) 已引入 `SplashKvNvfp4` 与 `SplashKvFormat<CacheElement>::Staged`，移植时必须保留 `Staged` 类型别名与 `Packed` (NVFP4) 路径，仅对 `int8_t` 启用 `StageKeys` 和 `kStagedQueryBlocks = 1`。
- 旧文档第 5 项提到的 Strata 元数据提前预取每轮仅几十字节（`kSparseSgfBlocks = 8`），在 KV 协作暂存面前收益极微，无需单独推进。
- 验证范围：普通页、重定位页（`Located = true`）、尾块、树掩码（`SplashAttentionTree`）、INT8 / BF16 / NVFP4 全部路径。[Qwen4 内核测试](../dev/tests/engine/qwen4_kernels_test.mm)

---

## 2. Block Indexer Swizzle 与零分 SIMD 归约（PR #144，高优先）

### 可移植部分

1. **Score 计算 XOR Swizzle**：在 [block_indexer.metal](../runtime/metal/kernels/shared/block_indexer.metal#L392) 的 `indexer_tile_products_sgf` 中，对 `q` 和 `k` 的 16-byte chunk 写入与读取施加 `c ^ (row & 7)` 异或置乱消除 threadgroup bank conflict，并用 `uint` 成对读取 `a_pair` 再移位转 FP32。
2. **Select 首轮零分合并与短历史寄存器缓存**：Qwen4 索引器分数经 ReLU 后含大量 `0.0f`，在 [indexer_select_row](../runtime/metal/kernels/shared/block_indexer.metal#L713) 首轮（`high == 30`）先用线程局部变量累加零分再 `simd_sum` 合并为每 simdgroup 单次 `atomic_fetch_add(&histogram[0])`，大幅降低原子热点；当每 simdgroup 的 word 数 `per <= 24` 时可将分数缓存在寄存器中，避免后续 radix pass 重复读 DRAM。

### 明确避坑（与 `1.8.0-m1` 冲突点）

- `1.8.0-m1` 已合并 `IndexerScoreTile` 的 `k / products` 联合体（16 KiB，2 TG/core）及屏障修复（`66ac358d`），**不要**重复引入 PR #144 的 `IndexerScoreTileSgf` 拷贝。
- `1.8.0-m1` 已引入长历史分片选择（`42798ea6`），且强依赖 `static_assert(kShardBins == (1u << kSelectBits))`（[block_indexer.metal](../runtime/metal/kernels/shared/block_indexer.metal#L819)）。PR #144 将 `kSelectBits` 从 `11` 改为 `8`、`BLOCK_INDEXER_SELECT_THREADS` 从 `1024` 改为 `256` 会直接破坏该契约；**移植时保持 `kSelectBits = 11` 与现有分片架构**，只移入 XOR swizzle 和零分 SIMD 归约（及按需评估寄存器缓存）。

---

## 3. MMA Prefill 128 线程 Split-K Staging 与 Prefill Split 档位（PR #144）

### 改动点

- **压缩 Stage 步幅**：[gguf_mma_tile.h](../runtime/metal/kernels/common/gguf_mma_tile.h#L26) 将 `kStride` 从 `kStep + 8`（40 half）改为 `kStep + 4`（36 half = 18 word），仍保持 8 字节对齐且无 bank conflict，直接减少 10% threadgroup 内存。
- **128 线程拆分半组加载（`SplitStage = true`）**：当前 [prefill_accumulate_rows](../runtime/metal/kernels/common/gguf_mma_tile.h#L228) 仅前 64 线程各加载整组权重（4 个 chunk），后 64 线程在加载阶段闲置。PR #144 在 `prefill_tile_split` 中新增 `stage_half_group` 与 `PrefillStageLoader<F, true>`，让全部 128 线程各只加载/解码 2 个 chunk，活寄存器减半，抬升 Apple7/8 Split-K prefill 的并发驻留。
- **窄 N / 短 K Prefill Split 档位**：在 [stagedProjection](../runtime/ops/KernelSelection.cpp#L214) 对 `Prefill` 区分 `N <= 256`（如 `256 x 8192` 的 `hyper.down`，`kMmaNarrowNPrefillTiers = {{3, 512, 8}}`）和 `K <= 4096`（`kMmaShortKPrefillTiers = {{8, 512, 4}}`），避免短 K 投影在 `>= 4 TG/core` 时为 partial 写回/归约付出净负开销。

### 验收要点

- 仅对 Apple7/8 生效，核对 `linear-plan --cpu` 与 `kernel_selection_golden.txt`（保证 Apple9+ 零变更）。
- 在 M2 Max 上同时测 GGUF（Q4_K / Q6_K / IQ4_XS）和 MLX（AF4G64）的 512 / 4K / 16K prefill（含开/关 `AneMixer` 两种状态）。

---

## 4. 放宽 Apple7/8 MMA `narrow()` 原地直读上限

`m2max` 已经落地了 8 行以内的 MMA `narrow()` 原地直读（[MoE.hpp](../runtime/ops/MoE.hpp#L453)、[moe_gguf_mma.metal](../runtime/metal/kernels/shared/moe_gguf_mma.metal#L30)），完全对齐了 Splash 原有的 `narrow()` 基础设施，不再需要像旧分析那样从零设计绑定槽位。

**进一步的直接机会**：
- Apple9/10/11 的 Staged `narrow()` 会让每个专家 tile 把整步所有输入行都乘一遍（9–16 行时做 16 行 matmul），因此在 Apple9 上只能止步于 `rows <= 8`（避免额外计算抵消省掉 gather 的收益）。
- 但 Apple7/8 的 MMA `RoutedInputPair`（[moe_gguf_mma.metal](../runtime/metal/kernels/shared/moe_gguf_mma.metal#L15)）是**按 tile 内实际路由行精准索引**的，完全没有多余行的无效计算。
- 因此只需评估将 Apple7/8 的 `moe.narrowRows` 从 `8` 放宽至 `16`（与 PR #144 一致，覆盖完整单 lane DFlash2 验证块），甚至进一步检查是否可以放宽至凡 `tileRows() == 8`（Qwen4 直到 32 行）均免 gather。
- **核查边界**：检查 `MoE.cpp` 中 `groupedInput` 与路由器 FP32 分数的别名复用、流式专家双阶段（resident / loaded）的输入生命周期以及 `gguf-moe-test` 9–16 行回归。[工作区计算](../runtime/ops/MoE.cpp#L86) · [绑定检查](../dev/tests/engine/gguf_moe_test.mm#L1013)

---

## 5. 推测查找的续写集中度信号（llama.cpp，可并行做观测）

[LookupProposals.cpp](../runtime/model/LookupProposals.cpp#L91) 的后缀自动机目前只追踪匹配后缀的最近一次出现（`recent`），不区分同一前缀在历史中的后续续写是否一致。在重复代码与工具调用场景下，相同前缀反复出现但参数各异时，盲目拉长复制链会挤占 DFlash2 的验证行预算。

- **增量设计**：参考 llama.cpp `ngram-map` 的多候选集中度思想，在现有 SAM 状态上只增量增加一个“相同后缀后续分布集中度”观测信号，**第一阶段仅记录该信号与实际接受深度的相关性，不改变选路**；验证强相关后再介入验证预算分配。
- **范围与约束**：统计严格限定在单请求内并设容量上限，覆盖恢复、回退、约束生成与停止边界；与模型权重里的 Qwen4 PLE n-gram 表完全独立。
- **验收**：用有效 tok/s、每轮产出与验证行数共同判优，不以草稿接受率单独判优。[动态验证成本](../runtime/model/StepCosts.cpp#L290) · [验证预算](../runtime/model/VerifyBudget.cpp#L117)

---

## 6. 3–4 行专家有效行数的独立寄存器路径（Strata / llama.cpp）

当前 `GGUF_COLUMN_ROWS = 2` 到 8-row staged MMA 之间存在明显断层：命中 3–4 行的专家 tile 会直接进入 8 行 MMA（产生 50%–62.5% 的填充与每步 threadgroup 屏障）。在 DFlash2 正常验证（8–16 行/步，专家高度复用）中，热门专家与共享专家落在 3–4 行的频率值得关注。

- **先看数据再写代码**：先通过第 0 步的 `--experts on` 统计 3–4 行 tile 的真实占比；若占比很低则立即停止。
- **严防 Apple7/8 寄存器悬崖**：[gguf_column_tile.h](../runtime/metal/kernels/common/gguf_column_tile.h#L110) 历史实测连 2 行常驻寄存器都曾导致 M1 Max 1-row 慢 14%，且 `ec0a7e02` 也专门做了单行寄存器降压。因此**绝不能直接调大 `GGUF_COLUMN_ROWS`**，必须为 3 行、4 行编写严格隔离的独立模板路径（分别针对 Gate/Up 和 Down），确保 1–2 行路径的寄存器数和指令序列零污染。
- **正确性**：与 MMA 路径求和顺序可能不同，需单独核对误差上界与哨兵越界保护。

---

## 7. 长上下文 QSA 历史分段 Top-K（MLX-LM）

MLX-LM 的 Qwen4 索引器在较长查询批次中沿历史块分段计算分数并增量合并 Top-K。当前 Splash 仅沿查询行分批，在完整 1M 窗口（262,144 个 4-token 块）下，256 行 FP32 分数缓冲区约 **256 MiB**。[分数步长](../runtime/model/Qwen4Steps.cpp#L60) · [工作区分配](../runtime/model/Qwen4Steps.cpp#L128)

- **不止是显存优化，更是 SLC 性能优化**：256 MiB 远超 M2 Max 的 **48 MB SLC**，写回再读出等于 ~512 MiB DRAM 往返；若沿历史块切分为 4,096 块一段（每段约 **4 MiB**），中间分数可全程留在 SLC 内。只要局部 Top-K 归并足够轻，对长提示 TTFT 同样可能是显著正收益。
- **验收**：长提示预填充验证，保持现有同分按块号决胜规则、尾块处理和 `mask` / 块列表接口，逐行核对选中块集合与顺序，同时对比峰值显存和 TTFT。

---

## 8. GDN 预填充：PR #144 v8 对照 `1.8.0-m1` BF16 暂存

### 为什么放弃旧文档的“4 线程/行（MLX-LM）”

[prefill/gdn.metal](../runtime/metal/kernels/prefill/gdn.metal#L21) 当前每线程已持有 `state[4]` + `kv[4]` + prefetch 寄存器。改成 4 线程/行会让每线程状态翻倍到 32 个 float，极易在 Apple8 上触发寄存器溢出与占用率断崖，换来的仅仅是每 token 省 2 条 `simd_shuffle_xor`——性价比极低，**不建议做**。

### 改为实测 PR #144 的 v8 思路

`1.8.0-m1` 已通过 **BF16 暂存 Q/K/V**（`bd9a88c1`）把 GDN scan 压到了 3 TG/core；PR #144 基于 `1.7.8-m1` 提出了另一种达到 3 TG/core 的 **v8 方案**：
- 每线程负责 **2 个相邻状态行**（`Rows = 32`、`GroupsPerHead = 4`），每次加载的 `key` / `query` 同时服务两行状态，输出用 `bfloat2` 写回；配合 `Block = 8` 单缓冲（FP32 staging 约 9,280 B -> 3 TG/core）。
- [gdn_prepare_prefill_phase](../runtime/metal/kernels/prefill/gdn.metal#L206) 去掉 `thread_index == 0` 独占算 `rsqrt` 后的多余屏障（所有线程直接算 `q_inv / k_inv`），无副作用可直接拿。

### 实施建议

1. 先单独合入 `gdn_prepare` 减屏障，并在 M2 Max 上把 PR #144 v8 与 `1.8.0-m1` 的 BF16 暂存直接做 ABBA 对照（亦可试探「2 行/线程 + BF16 暂存」是否不溢寄存器）。
2. 若 `--census on` 显示 GDN prefill 仍是大头，真正量级跃迁方向是 **chunkwise parallel（块内矩阵化走 MMA）**，而不是在 token-by-token 循环里微调 SIMD 宽度。
3. 沿用旧分析判断：暂不尝试 Strata 的 scan+norm/gate 融合（跨行归约、BF16 舍入与状态捕获边界复杂）。

---

## 9. PR #144 中的低风险微优化清单

以下改动独立性强、冲突极少，可随切片或单独合入验证：

| 项 | 位置 | 内容与适用范围 |
|---|---|---|
| PLE 复用 `PreparedInput` | [Qwen4ExpTarget.cpp](../runtime/model/Qwen4ExpTarget.cpp#L239) | `ple.key` 与 `ple.value` 共享 `h.pleRows`，复用一次 `PreparedInput` |
| Draft Attention Reduce 向量化 | [draft.metal](../runtime/metal/kernels/decode/draft.metal#L477) | `draft_attention_reduce_phase` 改 `float4` 累加与 `bfloat4` 写回 |
| PLE Prefill 并行 Hash | [Qwen4Steps.cpp](../runtime/model/Qwen4Steps.cpp#L445) | `tokens >= 256` 时用 `dispatch_apply` 分 128 行块并行计算（门控 Apple7/8 或先测开销） |
| 非融合 Hyper Mix 向量化 | [hyper_connection.metal](../runtime/metal/kernels/shared/hyper_connection.metal#L464) · [HyperConnection.cpp](../runtime/ops/HyperConnection.cpp#L117) | `hyper_connection_mix_vec4`（仅在未融合进 `gguf_column_u` 的 prefill 或 >2 行 decode 生效） |
| `gguf_float` `_r8` 变体 | [gguf_float.metal](../runtime/metal/kernels/shared/gguf_float.metal#L196) · [gguf_embedding_formats.h](../runtime/metal/kernels/common/gguf_embedding_formats.h#L323) | 对比 `m2max` 现有内核内 `if (live <= 8)`：`Fragments = 1u` 将 TG `parts` 减为 1/4，并补 `GgufEmbedAffine::decode8` |
| MLX 专属解码加速 | [linear_gguf_sgmatrix.metal](../runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal#L49) · [MoE.h](../runtime/metal/abi/MoE.h#L109) | 若需跑 MLX 4/8-bit 权重：引入 `DirectSpanChain`（消除 `coefs[]` TG 暂存）并扩展 `moe_mma_column_format` 覆盖全部 affine/FP8/MXFP4/Q4_0/Q5_0 |

---

## 10. 纯单 Token（`rows == 1`）无分组静态网格快路径

将旧文档的第 2 项（短批次融合选路+分组）与第 3 项（低复用直接计算）收敛为一个更精准的结论：

- **只做 `rows == 1` 静态快路径**：单行输入选 8 个路由专家必然互不相同（复用率恒为 1），加上 1 个共享专家共 9 个独立槽位。在专家全常驻且 `rows == 1` 时，直接按静态网格 `(columns, 9, 1)` 调度 Gate/Up 和 Down（按 `selectedExperts[slot]` 索引权重、直接读原输入、按原槽合并），**一步同时消除分组、gather 和间接 dispatch**，在单 token 场景直接覆盖第 2 项收益上限。
- **不泛化到多行低复用动态选路**：在 DFlash2 验证（`rows >= 4`）下，[MoE.cpp](../runtime/ops/MoE.cpp#L370) 实测单 lane 验证中位数仅占 30/65 个 tile（专家复用率 >2×），跳过分组会让权重访存翻倍，且未验证空行会触发空闲 TG 损耗（M3 Max 实测达 4.8%）。

---

## 明确暂缓或不采纳项（避坑记录）

| 项目 | 来源 | 暂缓 / 拒绝原因 |
|---|---|---|
| **通用短批次融合 Top-K 与分组** | Strata | ① Qwen4 `SharedGate`（[moe.metal](../runtime/metal/kernels/shared/moe.metal#L62)）依赖 256 线程固定归约序，改成 1 simdgroup/行会改变舍入；② `rows = 8..16` 强塞单 TG 丧失跨行并行度反而变慢；③ 叠加 `verified`/`streamed` 维护复杂；④ 整模型收益上限仅 ~0.1–0.3 ms；且切勿照搬 Strata `O(E × ne)` 扫描 |
| **GDN 4 线程/行** | MLX-LM | 每线程状态翻倍至 32 float，Apple8 易发生寄存器溢出与占用率断崖，收益远不抵风险 |
| **`requantizeAf8ToAf4 = true`** | PR #144 | 静默把 MLX 8-bit 权重有损重压缩为 4-bit，属于精度换速度（维护者已明确否决默认开启） |
| **全量 mmap + 后台 PLE 预热线程** | PR #144 | 在 >=48 GB Mac 上无视 `--ple-memory` 将整个 PLE 文件读入 page cache，与权重和 KV Cache 争内存 |
| **`StepCosts` 硬编码魔数** | PR #144 | `setRisingRowAddon(0.0, 8, 5.0, 6, 8192, 0.0)` 与 `observeContext` 过滤阈值针对单台 M1 Max + MLX 4-bit 拟合，不适配 38 核 M2 Max（尤其叠加 `AneMixer` 后） |
| **MoE `m8k2` K 维 2 分区** | PR #144 | 改变 K 累加顺序、TG stage 翻倍且与 `split` 互斥；`m2max` 已有逐位一致的 per-tile `PairedLanes`，仅在实测明确落后时再考虑 |
| **已被 `1.8.0-m1` 覆盖的 PR #144 改动** | PR #144 | `gguf_staged.h` AF8G 直接 FMA、`moe_combine_vec4`（1.8 已有更宽 `moe_combine_vec`）、无条件去掉 `step.decode` 的 `defersCombine`（破坏 1.8 多步 prefill 安全保护）、`kSelectBits = 8`（破坏 1.8 分片选择） |

---

## 验证与基准方案

每次只引入一个切片变量，固定权重、KV 格式、上下文、温度、缓存与编译选项。

### 第 0 步：先采集融合命令归因与专家直方图

```bash
make -j8 all build/engine-tests/gguf-moe-benchmark build/engine-tests/decode-profile

chat_args=$(.venv/bin/python -m dev.benchmarks.chat_prompts decode-profile \
  "$MODEL_ROOT" build/engine-tests/profile-chat.txt)

# 1. Plain 1-token 融合归因
build/engine-tests/decode-profile build/splash.metallib "$MODEL_ROOT" \
  $chat_args --widths 1 --warmups on --plain 1 --census on --attribute off \
  --prompt-tokens 2048 --cycles 64 --kv-format int8 --ple-memory 233M

# 2. DFlash2 正常服务（短/长上下文 + 专家路由统计）
build/engine-tests/decode-profile build/splash.metallib "$MODEL_ROOT" \
  $chat_args --widths 1 --warmups on --census on --experts on --attribute off \
  --prompt-tokens 2048 --cycles 64 --kv-format int8 --ple-memory 233M

build/engine-tests/decode-profile build/splash.metallib "$MODEL_ROOT" \
  $chat_args --widths 1 --warmups on --census on --experts on --attribute off \
  --prompt-tokens 16384 --cycles 32 --kv-format int8 --ple-memory 233M
```

### 微基准与端到端对照

| 层次 | 负载与指标 | 源码入口 |
|---|---|---|
| 专家微基准 | 随机与集中复用各测 1/2/4/8/16/32 行（补测 3、4 行与跨块尾），覆盖 GGUF（`q4k`/`q6k`/`iq4xs`）与 MLX（`af4g64`） | [gguf-moe-benchmark](../dev/benchmarks/gguf_moe_benchmark.mm#L1) |
| 融合 Profile | `decode-profile` A–B–B–A 交替，分别报告 prefill、decode GPU 中位数、wall ms/tok 与 tok/cycle | [decode-profile](../dev/benchmarks/decode_profile.mm#L1) |
| 真实服务吞吐 | 参照上游合并标准，用 `splash serve` 做 A–B–B–A（1 / 2 / 4 并发请求，GGUF + MLX，含长上下文重放），区分“每步更快”与“每步产出更多” | [HTTP 指标](../server/metrics.py#L390) |

### 正确性与采用条件

- **正确性测试**：每个切片须通过 `python3 dev/tools/check_architecture.py`、全部 C++/Metal 引擎测试（重点 `gguf-moe-test`、`qwen4-kernels`、`gdn-metal`、`linear-plan --cpu`、`kernel-selection`），并确保 Apple9–11 golden 零改动。[专家回归](../dev/tests/engine/gguf_moe_test.mm#L1640) · [Qwen4 内核测试](../dev/tests/engine/qwen4_kernels_test.mm) · [GDN 测试](../dev/tests/engine/gdn_metal_test.mm)
- **数值与精度**：保持累加顺序的改动要求逐位一致；改变归约序（如 GDN 或 3–4 行路径）须单列误差分布确认无退化；禁止任何静默降精度路径。
- **性能准入**：A–B–B–A 交替测量可重复稳定正收益、静默 GPU 基线下无主要场景回退（GGUF 与 MLX、短/长上下文、1/2/4 并发），才默认启用；否则保留基线并回退。
