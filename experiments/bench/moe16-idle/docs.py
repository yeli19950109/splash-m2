from pathlib import Path
p=Path('docs/m2-max-porting-analysis.md')
l=p.read_text().splitlines()
def line(n,s): l[n-1]=s
line(7,'**当前分支基于 1.8.1。** `fde4e64a` 合入上游，`3ffb048b` 修复 HyperLow 输出差异，`2b851e15` 加入单行 MoE 专用内核。`67d58c5a` 的第 1–3 项保留，第 4 项在 12 月 14 日独立复测后撤回。详见[分支复测](./m2-max-benchmark-results.md#7-单独复测-moe-原地读取上限)。')
line(10,'- **DFlash2 服务**。Apple7/8 保留 1–8 行原地读取。9–16 行恢复 gather。3–4 行专家独立寄存器列路径（第 6 项）在 8–16 行 `pooled` 测试中慢约 10.5%，已归档至 `exp/m2max-moe-column-3-4-rows`（`85e21579`）。后续优先评估第 5.1 节的变换查找。')
line(11,'- **单 token 解码**。已合入 [#166](https://github.com/paperniuk/splash/pull/166) 的有序下投影和 [#167](https://github.com/paperniuk/splash/pull/167) 的单行 Gate/Up。第 10 项的无分组静态网格仍是独立候选。')
line(19,l[18].replace('`m2max` / `67d58c5a`（前序 `1a0a4528`，底座 `1.8.0-m1` / `e9a0d815`）','1.8.1 / `ROLLBACK`，历史基准 `67d58c5a`'))
line(25,l[24].replace('Splash 相对链接以当前 `m2max` (`67d58c5a`) 为准。','Splash 源码链接指向本分支，历史测量按各节标注的提交复现。'))
line(27,'### `m2max` 当前实现与来源')
line(29,'1. **列投影与 Hyper-connection**。保留 `ec0a7e02` 的 `column_dot_live` 单行特化和每流一个 SIMD 组的融合上投影。`fde4e64a` 采用 1.8.1 的逐流归一化与小批量浮点投影。`3ffb048b` 恢复上游列分区策略，在符合条件的 1–2 行 HyperLow 下投影中使用[有序归约](../runtime/metal/kernels/decode/linear_gguf_ordered.metal)，修复旧 Split-K 改变 FP32 累加顺序导致的[输出分歧](./m2-max-benchmark-results.md#8-列投影修复与单行解码)。')
line(30,'2. **MoE**。`4dc37fdc`、`46589146` 和 `ec0a7e02` 引入按有效行数选择的 lane pairing 与 8 行直读。`2b851e15` 为 38 核 Apple8 上符合条件的 Q4_K、Q6_K 和 IQ4_XS 单行解码加入专用 Gate/Up 内核。`ROLLBACK` 撤回 `67d58c5a` 的 9–16 行扩展，保留单行路径。[执行计划](../runtime/ops/MoE.hpp) · [内核选择](../runtime/ops/KernelSelection.cpp) · [MMA 内核](../runtime/metal/kernels/shared/moe_gguf_mma.metal)')
line(34,l[33].replace('累计真实模型表现','历史基准 `67d58c5a` 的真实模型表现'))
line(36,l[35]+' 这组启动数据同时包含多项改动，不能单独归因于第 4 项。')
line(47,'| **4** | 已撤回（`ROLLBACK`） | DFlash2 服务 | Apple7/8 MMA 直读上限 8 → 16 行 | `67d58c5a` | 强制 16 行时，扩展版每步少 40 次 gather，平均 GPU 耗时增加 0.35% | 保留 8 行上限，16 行版归档于 `codex/apple78-moe16-retest` |')
line(68,l[67].split('（`>8`')[0]+'。`67d58c5a` 的 10–16 行预热降至 `39.51–39.82 ms`，该测量包含第 1–4 项改动。')
line(278,l[277].replace('（8–16 行/步）','（单 lane 的 `all` 常规步为 8 行，`auto` 动态选行）'))
assert l[118].startswith('## 4.') and l[129]=='---'
l[118:129]=['''## 4. Apple7/8 MoE 原地读取上限恢复为 8 行

`67d58c5a` 把 [`moe.narrowRows`](../runtime/ops/KernelCalibration.hpp) 从 8 提高到 16，仍用 8 行 MMA tile。扩展版通过 `RoutedInputPair` 按路由索引直接读取，强制验证 16 行时每步可少调度 40 次 `moe_gather_rows`。12 月 11 日的启动校准同时改变了稀疏注意力、索引器与预填充，无法单独衡量这项优化。

12 月 14 日用同一模型、固定 16 行验证步做了两组[交叉对照](./m2-max-benchmark-results.md#7-单独复测-moe-原地读取上限)。独立移植版从 8 行上限改为 16 行后平均快 1.24%，但在含 #166 和 #167 的 `m2max` 上仅 2/6 轮更快，平均从 41.832 ms 增至 41.977 ms。没有观察到稳定收益。

`ROLLBACK` 让 Apple7/8 的解码和预填充在 9–16 行恢复 gather，保留 1–8 行直读、单行 Gate/Up 与 8 行 MMA tile。Apple9 及以上策略不变。独立实验保存在 [`codex/apple78-moe16-retest`](https://github.com/yeli19950109/splash-m2/tree/codex/apple78-moe16-retest)，`7302e0bf` 为 8 行版，`d988c081` 仅增加 16 行上限及相应测试。
''']
p.write_text('\n'.join(l)+'\n')
