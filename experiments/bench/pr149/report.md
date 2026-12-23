# Splash #149 逐提交对照与 1.8.1 拆分验证

2026-12-14 · 38 核 M2 Max · 64 GB · Qwen4-35B-A3B Q4_K_M · DFlash2

## 结论

- [原 PR #149](https://github.com/paperniuk/splash/pull/149) 的主要单行收益来自第三个提交 `abc56339`。本次复测从 51.20 升至 57.67 GPU tok/s，约 +12.6%。同一轮 DFlash2 每周期从 33.04 降至 32.50 ms，跨版本都接受约 2.15 tokens/cycle。
- [#166](https://github.com/paperniuk/splash/pull/166) 仅更改 Apple7/8 的列投影分区。1.8.1 单行吞吐提高 7.3%，八行 DFlash2 没有明显改善。两个版本各自重复稳定，但[基线](base-tokens.log)与[分区版](split-tokens.log)在第 7 个计时 token 分别输出 10776 和 60552。FP32 累加顺序有变化，尚未定位最早的数值差异。55 种格式的列投影参考测试通过。
- [#167](https://github.com/paperniuk/splash/pull/167) 只在 38 核 Apple8 的部分单行 MoE 解码中启用。Gate/Up 时间降低 24.3%，整轮耗时降低 2.5%，输出摘要与上游相同。相对于轮间波动，整轮差异较小。原 16 行优化从 41.45 变为 41.86 ms，本次没有复现收益。
- 本地合并 `fde4e64a` 采用 1.8.1 的逐流归一化和小行数浮点投影，保留本地多行 MoE 与 INT8 暂存实验。两份 PR 各自从 `26030393` 拆出，单独测量，不能相加计算总收益。2K 下 INT8 暂存降低了稀疏内核时间，DFlash2 整轮基本持平。

## 验证范围

- 两份 PR 的架构检查及 8,533 组调度检查通过。[Split-K](identity-split.log) 与 [MoE](identity-pair.log) 均保持上游全部 6,209 个 Metal 内核一致。MoE 另增 1 个独立内核。
- [列投影](split-gguf-projection.log)、[Qwen4](split-qwen4-kernels.log)、[Qwen4 逐位](split-bitwise.log)、[三种 MoE 格式](finalmoe-three.log)通过。完整着色器验证下，通用 MoE 和 Q8 测试遇到设备编译错误，在原始上游同样复现。未完成全格式扫描。独立运行的四组 MoE 逐位对照和[稀疏注意力子集](target-sparse.log)通过着色器验证。
- 本地合并通过架构、调度、执行计划和 Qwen4 测试。[INT8](runs/draft-merge-smoke.log) 和 [NVFP4](runs/nvfp4-merge-smoke.log) 均完成实际模型解码。只有 M2 Max 实机数据，未在 M1 Pro 上复测。

## 测量方法

以下各表使用单请求、2048 token 提示、INT8 KV 和 BF16 激活。每轮取 decode-profile 的融合 GPU 周期中位数，再取两轮算术平均。单行模式的 GPU tok/s 为 1000 除以平均毫秒数。DFlash2 表中的 tokens/cycle 是每轮接受的平均 token 数。回放和内核时间来自独立的 census，均以毫秒计，不与融合总时间相加。点击两轮毫秒数可读原始日志。零表示当轮没有命中这个内核。

## 原 PR 的提交归因

基线和三个累积提交依次为 A、B、C、D，依次测试 ABCDDCBA，每轮 48 周期、8 个回放周期。使用当前机器上的本地模型，不假设与历史测试的软硬件状态完全一致。旧版单行和部分草稿测试期间，另一个注意力正确性测试也在运行。小幅差异需要独立复查。

### 单行解码

| 版本 | 第一轮 ms | 第二轮 ms | 平均 ms | 单行 GPU tok/s | 回放 ms | Gate/Up | Gather | HC down | 归一化 | 稀疏注意力 | 输出摘要 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 353e4daf | [19.26](runs/plain-353e4daf-1.log) | [19.80](runs/plain-353e4daf-2.log) | 19.530 | 51.20 | 19.690 | 2.028 | 0.084 | 2.769 | 1.139 | 1.572 | 7f6eec19e002a554 |
| 0bf5035c | [19.17](runs/plain-0bf5035c-1.log) | [19.35](runs/plain-0bf5035c-2.log) | 19.260 | 51.92 | 18.950 | 1.534 | 0.000 | 2.758 | 1.126 | 1.595 | 7f6eec19e002a554 |
| 13124e0d | [20.24](runs/plain-13124e0d-1.log) | [19.56](runs/plain-13124e0d-2.log) | 19.900 | 50.25 | 18.910 | 1.540 | 0.084 | 2.758 | 1.075 | 1.567 | 7f6eec19e002a554 |
| abc56339 | [17.11](runs/plain-abc56339-1.log) | [17.57](runs/plain-abc56339-2.log) | 17.340 | 57.67 | 16.875 | 1.871 | 0.000 | 1.333 | 0.710 | 1.605 | 7f6eec19e002a554 |

### DFlash2

| 版本 | 第一轮 ms | 第二轮 ms | 平均 ms | tokens/cycle | 回放 ms | Gate/Up | Gather | HC down | 归一化 | 稀疏注意力 | 输出摘要 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 353e4daf | [33.46](runs/draft-353e4daf-1.log) | [32.62](runs/draft-353e4daf-2.log) | 33.040 | 2.15 | 33.700 | 7.982 | 0.106 | 0.000 | 1.051 | 1.622 | ed1d41af7a75a0c3 |
| 0bf5035c | [31.72](runs/draft-0bf5035c-1.log) | [32.66](runs/draft-0bf5035c-2.log) | 32.190 | 2.15 | 33.070 | 7.258 | 0.120 | 0.000 | 1.183 | 1.594 | ed1d41af7a75a0c3 |
| 13124e0d | [32.68](runs/draft-13124e0d-1.log) | [33.85](runs/draft-13124e0d-2.log) | 33.265 | 2.15 | 33.430 | 7.412 | 0.120 | 0.000 | 1.196 | 1.627 | ed1d41af7a75a0c3 |
| abc56339 | [32.74](runs/draft-abc56339-1.log) | [32.26](runs/draft-abc56339-2.log) | 32.500 | 2.15 | 33.290 | 8.028 | 0.000 | 0.000 | 0.802 | 1.610 | ed1d41af7a75a0c3 |

## 1.8.1 独立分支

顺序为基线、列投影、单行 MoE、单行 MoE、列投影、基线。每轮 48 周期，8 个回放周期。每个改动单独基于 26030393。

| 版本 | 第一轮 ms | 第二轮 ms | 平均 ms | 单行 GPU tok/s | 回放 ms | Gate/Up | Gather | HC down | 归一化 | 稀疏注意力 | 输出摘要 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 上游 26030393 | [18.55](runs/plain-base-11.log) | [18.76](runs/plain-base-12.log) | 18.655 | 53.60 | 19.435 | 2.107 | 0.095 | 2.870 | 0.443 | 1.336 | 757939e8e98e3185 |
| Split-K efeab6e1 | [17.29](runs/plain-split-5.log) | [17.47](runs/plain-split-6.log) | 17.380 | 57.54 | 17.920 | 2.138 | 0.108 | 1.607 | 0.487 | 1.336 | c622f808532dcfa9 |
| 单行 Gate/Up 3f7ae6cc | [18.41](runs/plain-finalmoe-1.log) | [17.95](runs/plain-finalmoe-2.log) | 18.180 | 55.01 | 18.840 | 1.595 | 0.000 | 2.990 | 0.499 | 1.347 | 757939e8e98e3185 |

## 1.8.1 多行 MoE 复查

固定 16 行验证步，ABBA，每轮 48 周期。这里的旧 MoE 是将原 m2max 的多行策略单独移植到 1.8.1 的实验版。

| 版本 | 第一轮 ms | 第二轮 ms | 平均 ms | tokens/cycle | 回放 ms | Gate/Up | Gather | HC down | 归一化 | 稀疏注意力 | 输出摘要 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 上游 | [41.94](runs/rows16-base-1.log) | [40.96](runs/rows16-base-2.log) | 41.450 | 2.48 | 43.590 | 11.498 | 0.169 | 0.000 | 0.632 | 2.059 | aa49e6a1a81d1bb1 |
| 旧 MoE | [41.50](runs/rows16-moe-1.log) | [42.22](runs/rows16-moe-2.log) | 41.860 | 2.48 | 43.555 | 11.485 | 0.000 | 0.000 | 0.627 | 2.061 | aa49e6a1a81d1bb1 |

## 1.8.1 初筛

每轮 16 周期，4 个回放周期。归一化、稀疏注意力均分别与上游交叉。部分初筛与编译并行，主要观察内核方向。归一化试验在新版运行时上换回旧 staged 计算，两个版本的归约顺序不同。涉及输出摘要变化的结果要结合数值测试判断，不能直接用接受率推断算子加速。

### 单行

| 版本 | 第一轮 ms | 第二轮 ms | 平均 ms | 单行 GPU tok/s | 回放 ms | Gate/Up | Gather | HC down | 归一化 | 稀疏注意力 | 输出摘要 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 上游对照 1 | [18.95](runs/plain-base-1.log) | [18.92](runs/plain-base-2.log) | 18.935 | 52.81 | 19.110 | 2.045 | 0.083 | 2.983 | 0.404 | 1.353 | 3f8e95a765b89fb9 |
| 旧 staged norm | [19.43](runs/plain-norm-1.log) | [18.79](runs/plain-norm-2.log) | 19.110 | 52.33 | 19.185 | 2.056 | 0.093 | 2.814 | 0.688 | 1.316 | d057e0329bf26d74 |
| 上游对照 2 | [19.80](runs/plain-base-3.log) | [18.86](runs/plain-base-4.log) | 19.330 | 51.73 | 18.535 | 2.057 | 0.085 | 2.835 | 0.435 | 1.349 | 3f8e95a765b89fb9 |
| 本地 INT8 暂存 | [20.55](runs/plain-sparse-1.log) | [18.65](runs/plain-sparse-2.log) | 19.600 | 51.02 | 18.915 | 2.058 | 0.083 | 2.878 | 0.408 | 1.261 | 3f8e95a765b89fb9 |
| 上游对照 3 | [18.21](runs/plain-base-7.log) | [18.42](runs/plain-base-8.log) | 18.315 | 54.60 | 18.615 | 2.033 | 0.085 | 2.770 | 0.406 | 1.341 | 3f8e95a765b89fb9 |
| 原多行 MoE | [18.78](runs/plain-moe-1.log) | [18.72](runs/plain-moe-2.log) | 18.750 | 53.33 | 18.550 | 1.878 | 0.000 | 2.776 | 0.422 | 1.307 | 3f8e95a765b89fb9 |
| 仅 Split-K | [17.31](runs/plain-split-1.log) | [17.82](runs/plain-split-2.log) | 17.565 | 56.93 | 17.330 | 2.033 | 0.085 | 1.383 | 0.410 | 1.304 | 8ca77688f1b4c3a6 |

### DFlash2

| 版本 | 第一轮 ms | 第二轮 ms | 平均 ms | tokens/cycle | 回放 ms | Gate/Up | Gather | HC down | 归一化 | 稀疏注意力 | 输出摘要 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 上游对照 1 | [35.66](runs/draft-base-1.log) | [30.19](runs/draft-base-2.log) | 32.925 | 2.12 | 31.600 | 8.664 | 0.121 | 0.000 | 0.445 | 1.343 | dbedd3de6dee3543 |
| 旧 staged norm | [31.09](runs/draft-norm-1.log) | [32.12](runs/draft-norm-2.log) | 31.605 | 2.50 | 30.995 | 8.024 | 0.105 | 0.000 | 0.671 | 1.317 | 82e3f58708093b3e |
| 上游对照 2 | [31.18](runs/draft-base-3.log) | [34.82](runs/draft-base-4.log) | 33.000 | 2.12 | 30.545 | 8.622 | 0.105 | 0.000 | 0.409 | 1.351 | dbedd3de6dee3543 |
| 本地 INT8 暂存 | [31.34](runs/draft-sparse-1.log) | [34.61](runs/draft-sparse-2.log) | 32.975 | 2.12 | 30.575 | 8.543 | 0.105 | 0.000 | 0.418 | 1.280 | dbedd3de6dee3543 |
| 上游对照 3 | [31.76](runs/draft-base-7.log) | [31.40](runs/draft-base-8.log) | 31.580 | 2.12 | 31.505 | 8.634 | 0.105 | 0.000 | 0.409 | 1.317 | dbedd3de6dee3543 |
| 原多行 MoE | [31.34](runs/draft-moe-1.log) | [32.65](runs/draft-moe-2.log) | 31.995 | 2.12 | 32.130 | 8.721 | 0.000 | 0.000 | 0.410 | 1.336 | dbedd3de6dee3543 |
| 仅 Split-K | [32.21](runs/draft-split-1.log) | [30.89](runs/draft-split-2.log) | 31.550 | 2.12 | 31.640 | 8.763 | 0.104 | 0.000 | 0.424 | 1.340 | dbedd3de6dee3543 |

## 复现参数

```sh
build/engine-tests/decode-profile build/splash.metallib "$MODEL_ROOT" \
  --widths 1 --kv-format int8 --prompt-tokens 2048 --cycles 48 --verify-rows all \
  --attribute off --census on --census-cycles 8 --activations bf16 --plain 1
```

DFlash2 使用相同命令并去掉 `--plain 1`。16 行对照将其替换为 `--step-rows 16`。完整原始日志位于 [runs](runs/)。
