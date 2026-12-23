# m2max 合并 #166 和 #167 的验证记录

2026-12-14 · Apple M2 Max 38 核 GPU · 64 GB · OpenUncensored Qwen4-35B-A3B Q4_K_M · DFlash2 · INT8 KV

## 结论

- 同一台机器、同一模型下，单行解码提升 6.1%，DFlash2 和 16 行固定验证未观察到回退。16 行最后一轮基线在另一组 GPU 工作出现后延迟启动，因此仅用于回归检查。第一轮基线为 41.33 ms，合并版两轮均值 41.29 ms。
- 新旧命令的三组冷提示平均端到端耗时分别下降 6.94%、1.43% 和 3.62%，合计下降 3.59%。每个版本每个场景各两次，全部未命中提示缓存。自动验证行数下，部分回答的输出摘要和步数不同，固定行数对照则用于检查可重复性。
- Hyper-connection 的归一化使用上游 1.8.1 的逐流内核。单行、DFlash2、16 行日志中都有 `hyper_connection_combine_norm_streams1_2048`。有序归约针对下投影，原融合上投影仍保留。
- 安装包构建标识已验证，70 个打包文件与工作区构建和源码一致。构建时工作区有两份已有文档改动，未纳入代码提交或安装包。

## 引擎对照

A 为原分支 `fde4e64a`，B 为同步 [#166](https://github.com/paperniuk/splash/pull/166) 的 `3ffb048b`，C 为继续同步 [#167](https://github.com/paperniuk/splash/pull/167) 的 `2b851e15`。单行按 ABCCBA 顺序测试，DFlash2 和 16 行按 ACCA。单请求、2,048 token 提示、BF16 激活、每轮 48 个周期、`--verify-rows all`。每轮取融合 GPU 周期中位数，再取两轮均值。单行 GPU 吞吐为 1,000 除以平均毫秒数。下投影和 Gate/Up 时间来自 8 次 census 回放，不能直接相加来推断整轮速度。

| 场景 | 版本 | 第一轮 ms | 第二轮 ms | 平均 ms | 单行 tok/s | 下投影 ms | Gate/Up ms | 输出摘要 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 单行 | A | [16.91](runs/plain-before-1.log) | [18.17](runs/plain-before-2.log) | 17.540 | 57.01 | 1.399 | 1.936 | c622f808532dcfa9 |
| 单行 | B | [16.71](runs/plain-ordered-1.log) | [17.13](runs/plain-ordered-2.log) | 16.920 | 59.10 | 1.343 | 1.941 | 757939e8e98e3185 |
| 单行 | C | [16.66](runs/plain-combined-1.log) | [16.39](runs/plain-combined-2.log) | 16.525 | 60.51 | 1.397 | 1.587 | 757939e8e98e3185 |
| DFlash2 | A | [30.97](runs/draft-before-1.log) | [30.21](runs/draft-before-2.log) | 30.590 | — | — | 8.514 | 994a70de676fa6b4 |
| DFlash2 | C | [30.30](runs/draft-combined-1.log) | [30.31](runs/draft-combined-2.log) | 30.305 | — | — | 8.502 | 994a70de676fa6b4 |
| 16 行验证 | A | [41.33](runs/rows16-before-1.log) | [43.34](runs/rows16-before-2.log) | 42.335 | — | — | 11.264 | aa49e6a1a81d1bb1 |
| 16 行验证 | C | [40.97](runs/rows16-combined-1.log) | [41.61](runs/rows16-combined-2.log) | 41.290 | — | — | 11.302 | aa49e6a1a81d1bb1 |

## 正确性与原有优化

- [编译内核对照](identity.log)显示原有 6,213 个入口全部一致，新加 `gguf_column_l_ordered` 和 `moe_expert_gguf_mma_m8_paired_gate_up`。原版的 MoE 多行直读、双行 lane pairing、HyperMix、INT8 稀疏注意力、Block Indexer、MMA 预填充、ANE Mixer 仍保留。
- [调度](selection.log)覆盖 23 种模拟设备及 8,533 组计划。列投影恢复上游归约顺序，保留本地 144 组与上游不同的选择记录。Apple9+ 调度摘要没有变化。
- [列投影](column-test.log)覆盖 55 种格式、220 组逐字节比较及回退路径。另有 [Qwen4 逐位测试](bitwise.log)、[着色器验证](qwen.log)和 [MoE 回归](moe.log)（Q4_K、Q6_K、IQ4_XS）。

- [聊天](runs/combined-chat.ids) 48 个 token ID 和上游逐个对照，全部一致。
- [计数](runs/combined-counting.ids) 128 个 token ID 和上游逐个对照，全部一致。
- [双行](runs/combined-two.ids) 48 个 token ID 和上游逐个对照，全部一致。
- [DFlash2](runs/combined-draft.ids) 34 个 token ID 和上游逐个对照，全部一致。

## 本机命令服务对照

用原 `1.8.0-m2max` 和候选 `1.8.1-m2max`，按旧、新、新、旧顺序单独启动。只访问本机回环地址，使用本地权重、`--weights auto --verify-rows auto --max-context 8192 --max-cache-disk 0`。先预热，再分别请求 192 个 token。耗时不含进程启动，首 token 延迟与流式速度由 HTTP 客户端计时。输入长度、缓存命中、步数、输出摘要见[原始记录](service.log)。两个安装版本同时含上游升级和分支优化，差异不能单独归因给两个 PR。

| 场景 | 版本 | 输入 token | 总耗时 s | 首 token s | 解码 tok/s | 每步 GPU ms | 输出摘要 |
|---|---|---:|---:|---:|---:|---:|---|
| 代码 | old | 474 | 2.200 | 0.419 | 107.44 | 31.376 | 5ab9f1c6b7517874 |
| 代码 | new | 474 | 2.047 | 0.416 | 117.37 | 30.193 | c62adfbe2d91be1f, e69535df952412fc |
| 中等提示 | old | 2047 | 3.492 | 1.526 | 97.17 | 32.675 | 21aa816b7ac8be00 |
| 中等提示 | new | 2047 | 3.442 | 1.500 | 98.39 | 32.095 | 429dfc499aad8b3c, df6696eb4071530d |
| 长提示 | old | 4108 | 4.296 | 3.297 | 191.24 | 32.835 | 41a58c6fb95c5a71 |
| 长提示 | new | 4108 | 4.140 | 3.255 | 215.60 | 31.586 | 8f897f133fe91bb9 |

old 共 6 个请求，平均总耗时 3.329 s。

new 共 6 个请求，平均总耗时 3.210 s。

## 安装结果

`/Users/USER/.local/bin/splash-m2` 使用独立的 `Splash-M2/current` 运行目录，版本为 `1.8.1-m2max`，对应提交 `2b851e15`。安装后通过[真实请求](installed-check.log)验证，输入 258 个 token，生成 48 个 token，服务正常退出。已删除旧运行目录。测试范围为上述模型与 38 核 M2 Max。
