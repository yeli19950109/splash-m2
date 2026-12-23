# Splash M2 Max 实验归档

2026-12-23 整理。此分支的源码来自 Splash 1.8.2-m1 的 `9fbac1ee`。第一个归档提交 `eb321d55` 原样保存了 splash-182-columns 工作树的四个暂存文件。后续提交只存放实验资料。日常开发和发布请使用 m2max。

## 查找记录

| 实验 | 报告和原始材料 |
|---|---|
| Qwen4 合并 Q 投影 1.9.1 | [实测与结论](https://github.com/yeli19950109/splash-m2/blob/02e34e337639b3167eee7c6e18d6d2c24f6522ed/docs/q-projection-191/README.md) · [试验设计](https://github.com/yeli19950109/splash-m2/blob/02e34e337639b3167eee7c6e18d6d2c24f6522ed/docs/q-projection-191/METHODS.md) · [两轮汇总](https://github.com/yeli19950109/splash-m2/blob/02e34e337639b3167eee7c6e18d6d2c24f6522ed/docs/q-projection-191/summary.csv) · [856 条记录](https://github.com/yeli19950109/splash-m2/blob/02e34e337639b3167eee7c6e18d6d2c24f6522ed/docs/q-projection-191/samples.csv) · [还原补丁](patches/02e34e33-q-projection-191.patch) |
| G8 INT8 KV 128 线程 HalfStage | [实验报告](https://github.com/yeli19950109/splash-m2/blob/4a2f520f1f9e9baeed3eb05d5b0a1af69f9c1ab0/docs/halfstage128-191/README.md) · [四份候选补丁](https://github.com/yeli19950109/splash-m2/blob/4a2f520f1f9e9baeed3eb05d5b0a1af69f9c1ab0/docs/halfstage128-191/ARCHIVE.md) · [128 对结果](https://github.com/yeli19950109/splash-m2/blob/4a2f520f1f9e9baeed3eb05d5b0a1af69f9c1ab0/docs/halfstage128-191/results/summary.csv) · [4K](https://github.com/yeli19950109/splash-m2/blob/4a2f520f1f9e9baeed3eb05d5b0a1af69f9c1ab0/docs/halfstage128-191/results/model.csv) · [8K](https://github.com/yeli19950109/splash-m2/blob/4a2f520f1f9e9baeed3eb05d5b0a1af69f9c1ab0/docs/halfstage128-191/results/long.csv) · [还原补丁](patches/4a2f520f-halfstage128-191.patch) |
| Qwen4 末层预填充裁剪 1.9.1 | [结论与复测步骤](https://github.com/yeli19950109/splash-m2/blob/600f8e77e876cc37e5728a565f94f9bba4ecbaa1/docs/prefill-lastrow-191/README.md) · [计时记录](https://github.com/yeli19950109/splash-m2/blob/600f8e77e876cc37e5728a565f94f9bba4ecbaa1/docs/prefill-lastrow-191/samples.csv) · [数值对照](https://github.com/yeli19950109/splash-m2/blob/600f8e77e876cc37e5728a565f94f9bba4ecbaa1/docs/prefill-lastrow-191/parity.csv) · [还原补丁](patches/600f8e77-prefill-lastrow-191.patch) |
| M2 Max ANE 预填充 #142 | [结论与复测步骤](https://github.com/yeli19950109/splash-m2/blob/494d4fdc976fb06ced73647227c9e41ac31e791b/docs/m2max-ane142.md) · [96 条主测](https://github.com/yeli19950109/splash-m2/blob/494d4fdc976fb06ced73647227c9e41ac31e791b/docs/m2max-ane142-samples.csv) · [36 条复测](https://github.com/yeli19950109/splash-m2/blob/494d4fdc976fb06ced73647227c9e41ac31e791b/docs/m2max-ane142-fixed.csv) · [还原补丁](patches/494d4fdc-ane142-m2max.patch) |
| 1.8.2 有序列投影 | [原始补丁](patches/ordered-182.patch) · [复测](bench/pr166-182/report.md) · [对照](bench/ordered/README.md) |
| 1.8.1 MoE 原地读取 | [16 行复测](worktrees/splash-181-moe16/retest/report.md) · [脚本与原始结果](worktrees/splash-181-moe16/retest/) · [空闲复测](bench/moe16-idle/report.md) |
| Shadow 查找 | [上游工作树的测试日志](worktrees/splash-upstream-shadow/) · [m2max 结果](bench/shadow-m2max/) |
| 早期解码与投影 | [PR 149](bench/pr149/report.md) · [PR 166](bench/m2max-166/report.md) · [PR 166 修复](bench/pr166-fix/) |
| SC117 内核测量 | [报告](bench/census-sc117-20261217/report.html) · [计时数据](bench/census-sc117-20261217/runs.csv) |
| 1.9.1 合并验证 | [GPU 测试](checks/gpu-tests/2026-12-22-m1-port191/SUMMARY.md) · [PR 192 补丁](checks/pr192/2026-12-22/README.md) · [上游合并日志](bench/merge-8f16763d-logs/) |
| SC117 服务对照 | [交互报告](reports/sc117-2df0440d/index.html) · [样本](reports/sc117-2df0440d/samples.csv) · [运行记录](bench/sc117-abba-2df0440d/) |
| 1.9.1 解码拆分 | [报告](reports/sc117-decode-8f16763d/README.md) · [六份独立补丁](bench/picks-191/patches/) |
| SC117 与 OpenUncensored 的单行配对 | [最终报告](reports/moe-q4k-191/README.md) · [104 次测量](reports/moe-q4k-191/samples.csv) · [日志与脚本](bench/pair191/) |

## Qwen4 合并 Q 投影

**收益有限，停止推进，未合入 `m2max`。** 38 核 M2 Max 上，SC117 和 OpenUncensored 的预填充吞吐合计在首轮和复测都提升 0.72%，合成日志提示提升 0.89%。复测两套权重分别提升 0.85% 和 0.60%。上游原生 GPU 合并 Q/K/V 的复测合计基本持平。856 次冷请求含 768 次正式计时，同一计算模式下的首步全词表 logits 与后续 token 一致。

[实验分支](https://github.com/yeli19950109/splash-m2/tree/archive/m2max-q-projection-191-20261223) 基于 `m2max` 的 `bc2cf783`，包含合并查询头的 `1b6c6a4b` 和记录三组对照的 `02e34e33`。在 `bc2cf783` 应用[完整补丁](patches/02e34e33-q-projection-191.patch)可还原归档文件树。上游 `8f16763d` 的原生 GPU 方案和移植门控方案均在[复现说明](https://github.com/yeli19950109/splash-m2/blob/02e34e337639b3167eee7c6e18d6d2c24f6522ed/docs/q-projection-191/METHODS.md)中，分开使用。

## G8 INT8 KV 128 线程 HalfStage

**保留上游实现，未合入 `m2max`。** 128 对单层注意力输出逐字节一致。K/V 交错加载版在含 QSA 索引器的单层测试中，预填充耗时下降 1.16%，验证耗时增加 7.98%。SC117 实测的 4K 和 8K 预填充配对吞吐中位数分别变化 −0.13% 和 −0.21%，没有稳定收益。

[实验分支](https://github.com/yeli19950109/splash-m2/tree/archive/m2max-halfstage128-191-20261223)保留了实测候选 `becf0f68` 和归档资料 `4a2f520f`。在上游 `apple7-m1-1.9.1` 的 `8f16763d` 上应用[完整补丁](patches/4a2f520f-halfstage128-191.patch)可恢复归档文件树。四种方案的单独补丁也都基于该上游版本，独立使用。

## Qwen4 末层预填充裁剪

**停止推进，未并入 `m2max`。** SC117 的 21 组对照中，保留完整注意力并裁剪 HC 和 MoE 后，吞吐提升 2.28%。再裁剪注意力后，相对原版提升 2.15%。两套权重的 25 个数值样本中，第一步有 12 个出现浮点差异，第二步没有引入额外差异。OpenUncensored 的计时中途停止。

[实验分支](https://github.com/yeli19950109/splash-m2/tree/archive/m2max-prefill-lastrow-191-20261223)直接基于上游 `apple7-m1-1.9.1` 的 `8f16763d`。两个实验提交依次为 `2fa8df49` 和 `51b6701e`。从 `8f16763d` 应用[完整补丁](patches/600f8e77-prefill-lastrow-191.patch)可还原归档提交 `600f8e77` 的完整文件树。

## #142 的 ANE 预填充对照

**保留 `m2max` 默认的仅门控配置。** 在 38 核 M2 Max 上，完整卸载 V/Q 和门控多占 656 MiB，SC117 和 OpenUncensored 的预填充吞吐在自动验证下分别下降 12.99% 和 8.24%，固定验证行数后分别下降 8.76% 和 7.73%。新版仅门控在两组对照中与原版的合计差异都不到 1%。

[实验分支](https://github.com/yeli19950109/splash-m2/tree/archive/m2max-ane-142-20261223)保留从 `dd51ffcc` 到 [`494d4fdc`](https://github.com/yeli19950109/splash-m2/commit/494d4fdc976fb06ced73647227c9e41ac31e791b) 的四个提交。要单独恢复实验，请在 `dd51ffcc` 的干净工作树上应用 [完整补丁](patches/494d4fdc-ane142-m2max.patch)。补丁含代码、测试、复测脚本、报告和 132 条计时数据。应用后的完整 Git 树与实验分支一致。

## 恢复补丁

在 `9fbac1ee` 的干净工作树中执行 `git cherry-pick eb321d55` 即可还原原暂存区的改动。也可以对上表中的原始补丁执行 `git apply --check` 和 `git apply`。两种方法选一种。其他实验的补丁基线见对应报告。

## 补充的三项 MoE 实验

下列补丁分别记录单次实验相对父提交的差异。它们是不同的对照方案，不能依次叠加。每项都已在临时 Git 索引中应用，得到的完整源码树与原实验提交相同。补丁不包含提交者邮箱、模型或构建产物。

| 实验提交 | 基线 | 补丁 |
|---|---|---|
| `3ad32a31` | `56a2a493` | [仅 Q4_K 路由配 Q8_0 共享](patches/3ad32a31-q4k-q80.patch) |
| `304374a5` | `8f16763d` | [单行专家配对和共享 Q8_0](patches/304374a5-single-row.patch) |
| `85e21579` | `b4119a09` | [3–4 行寄存器列路径，负收益](patches/85e21579-moe-3-4-rows.patch) |

在对应基线上用 `git apply` 应用单个补丁。要恢复第一项，先在 `8f16763d` 上应用已有的 [single.patch](bench/picks-191/patches/single.patch)，得到 `56a2a493` 对应的源码，再应用第一项补丁。其他两项直接使用表中的基线即可。

## 资料范围

- bench 保存已完成的项目实验。worktrees 保存移除旧工作树前提取的实验文件。checks 保存合并验证，reports 保存汇总。文件摘要见 [SHA256SUMS](SHA256SUMS)。
- 脚本记录当时的运行方式，部分依赖原目录结构、本地模型、特定提交和 Python 环境。个人主目录和临时路径已替换，历史补丁中的作者邮箱做了脱敏。原始 ordered-182.patch 保持不变。
- 未收录模型、密钥、虚拟环境、外部语料、安装包或编译缓存。独立运行中的 open-auto-check 未纳入本次快照。
