# M2 Max 上的 Qwen4 末层预填充裁剪

**2026-12-23 归档，停止推进，未合入 `m2max`。** SC117 上，单独裁剪 HC 和 MoE 提升了 2.28% 的预填充吞吐。再加末层注意力裁剪后，相对原版提升 2.15%。第一步引入了浮点差异，第二步未显示稳定的额外吞吐收益。

| 版本 | Git 提交 | 最后一层的处理方式 |
|---|---|---|
| base | [8f16763d](https://github.com/paperniuk/splash/commit/8f16763dc3132197ef78996775fc096e8059a009) | 上游 `apple7-m1-1.9.1`，保留原有的 `lastOnly` 路由专家筛选 |
| hc | [2fa8df49](https://github.com/yeli19950109/splash-m2/commit/2fa8df491a4652a6a7241bf83bcc49beb8bf586f) | 完整执行注意力，再将 FFN 前的 Hyper Connection、MoE 和最终 Hyper Connection 缩到末行 |
| both | [51b6701e](https://github.com/yeli19950109/splash-m2/commit/51b6701ec8a9cdaa3928fe005cb9c64e559437ae) | 在 hc 上复用 Apple7/8 的末块注意力路径。稀疏选择只为最后一个 8 行块评分和构建列表，保留全部 KV 和索引写入 |

两步为累积改动，第二步的增量以 hc 为对照。参考 [incoai/splash #1215 的相关提交](https://github.com/incoai/splash/commit/9ead809f77a8225a714eeeb0493e5a4921e41898)。本次未引入该提交中其他层的分数缓冲压缩。

## 吞吐

Apple M2 Max，64 GiB 统一内存，macOS 27.4。单序列、INT8 KV、FP32 状态、BF16 激活、自动权重、常驻专家、PLE 缓存 256M、DFlash2，固定 `--verify-rows all`。模型为 Qwen4-35B-A3B 的 SC117 UD-Q4_K_XL 和 OpenUncensored Q4_K_M。输入取自上游 `serve1_messages(23000, sample)` 生成的合成日志前缀，两个模型分别使用样本 1 和 2。

| SC117 | 计入的 token 数 | 预填充总耗时 | 吞吐 | 相对 base |
|---|---:|---:|---:|---:|
| base | 64,512 | 52.839 秒 | 1,220.9 tok/s | 基线 |
| hc | 64,512 | 51.660 秒 | 1,248.8 tok/s | +2.28% |
| both | 64,512 | 51.727 秒 | 1,247.2 tok/s | +2.15% |

[92 条计时记录](samples.csv)包含两种模型每版各一次 4096-token 预热。SC117 的 512、2048、4096 tokens 各跑六组全排列，8192 tokens 跑三组轮换顺序，共 21 个三版对照组。OpenUncensored 在第八组中止，保留七个完整组和两条未配齐记录，不纳入上表。筛选条件为 `model=SC`、`warmup=0`、`complete_triplet=1`。

计时使用同一进程交错选择三条执行路径，每次冷启动请求。吞吐为总输入量除以原生预填充的总墙钟时间 `wall_ms`，不含模型加载、HTTP、分词、输出读回或后续解码。`gpu_ms` 为引擎 GPU 计时，`tail_ms` 累加各分块最后一个 Metal 命令缓冲区的时间，其中还包含其他工作。执行期间有速度波动，SC117 的 `thermal=1` 对应 fair。第二步相对 hc 的 −0.13% 不足以判断稳定加速或减速。

## 数值对照

[逐组结果](parity.csv)由独立构建的三个版本生成。共 25 个模型与长度组合，每组做三次两两比较。SC117 有 16 个长度，最长 16,384，OpenUncensored 有 9 个长度，最长 8,192。包含稀疏选块阈值 2052 及非整块输入。

- base 与 hc 的末行 BF16 隐藏状态和全词表 FP32 logits 在 12/25 组出现位差。最大 logits 绝对差为 0.01951814，出现在 OpenUncensored 2048 tokens，末行 2048 个分量中 730 个不同。
- hc 与 both 的 25 组末行隐藏状态和 logits 均逐位相同。三版的首选 token、KV 与索引、状态单元、DFlash2 捕获及环形缓冲区和窗口摘要均一致。固定后续 8 个 token 的 logits 一致。自由生成更长序列仍可能分叉。
- 已完成架构检查和独立数值对照。实验中止后未运行新增的专项 Metal 测试和中间张量追踪，尚未定位第一次舍入变化的具体算子。

## 复核

在本目录执行 `python3 verify.py` 可离线复算结果。完整复测脚本在 [replay](replay/) 中，需要本分支完整提交历史、Apple Silicon、Xcode Metal 工具、可导入 numpy 和 tokenizers 的 Python 及已安装模型。将 `SC` 和 `OU` 导出为两个模型根目录的绝对路径，执行 `bash replay/replay.sh`。它会新建临时目录，校验合成输入摘要，依次编译三个版本并运行完整计划，包括归档时中止的第二套计时。脚本由实验时各步骤整理而成，归档时只做了语法、输入重建和数据校验，没有重跑 GPU 测试。

归档保留代码、测试、测量脚本及汇总到单次请求和单次数值比较的数据。模型、原始张量、编译产物及本机路径不随归档发布。
