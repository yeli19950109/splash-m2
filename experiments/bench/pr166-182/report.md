# Splash 1.8.2 上的 PR #166 复测

2026-12-16 · macOS 27.3 · Apple M2 Max，38 核 GPU、64 GiB 统一内存

A 使用 [apple7-m1-1.8.2 的 9fbac1ee](https://github.com/paperniuk/splash/commit/9fbac1eeda90a5836629f0e8c01a4c333bb0d211)。B 在相同提交上应用 [#166](https://github.com/paperniuk/splash/pull/166) 从 `26030393` 到 `4d4d8697` 的全部差异。两份补丁的稳定 patch-id 均为 `be5a58a77b89bc4443f82f69805491b6ac370a04`。两个工作区独立编译，未混入 m2max 分支的其他改动。

## 单行解码

OpenUncensored Qwen4-35B-A3B Q4_K_M，模型快照 `81a0b3d8`，单请求，聊天提示 2,048 token，INT8 KV、BF16 激活、FP32 状态。每次单独启动原版 decode-profile，计时 48 个融合 GPU 周期，再用 8 个周期做 census。按 ABBA、BAAB 顺序串行执行，不剔除样本。

| 顺序 | 版本 | 融合 GPU 周期中位数 (ms) | 81 次投影的 census (ms/周期) |
|---|---|---:|---:|
| [1](run-1-A.log) | A | 18.39 | 2.960 |
| [2](run-2-B.log) | B | 17.12 | 1.456 |
| [3](run-3-B.log) | B | 17.33 | 1.411 |
| [4](run-4-A.log) | A | 18.47 | 2.952 |
| [5](run-5-B.log) | B | 17.16 | 1.467 |
| [6](run-6-A.log) | A | 18.48 | 2.931 |
| [7](run-7-A.log) | A | 18.48 | 2.957 |
| [8](run-8-B.log) | B | 17.27 | 1.446 |

按每次程序报告的中位数取四次均值，A 为 18.455 ms，B 为 17.220 ms，降低 6.69%。以 1,000 除以均值得到 54.19 → 58.07 GPU tok/s，提升 7.17%。投影独立回放从 2.950 降到 1.445 ms，降低 51.02%。独立回放结果不能直接加减推算融合周期。结论仅适用于本机这组固定单行负载。

## 一致性

八次正式计时输出摘要均为 `757939e8e98e3185`。另用记录 token ID 的独立构建逐个比较两个版本，以下 258 个 ID 全部一致，也与保留的 1.8.1 基线轨迹一致。

| 提示与模式 | 周期 | 保留的 token 数 | 两版摘要 |
|---|---:|---:|---|
| 聊天，单行 | 48 | 48 | `757939e8e98e3185` |
| 计数，单行 | 128 | 128 | `26cd60288ac89c10` |
| 聊天，双行 | 48 | 48 | `44fc80090e85b611` |
| 聊天，DFlash2 | 16 | 34 | `dbedd3de6dee3543` |

固定 `--verify-rows all`，双行和 DFlash2 仅用于输出对照。原始文件见 [计时数据](timing.json)、[验证记录](validation.log) 和 [本地复测脚本](measure.py)。

```sh
build/engine-tests/decode-profile build/splash.metallib "$MODEL_ROOT" \
  --widths 1 --kv-format int8 --prompt-tokens 2048 --verify-rows all \
  --attribute off --activations bf16 --prompt chat --cycles 48 \
  --plain 1 --census on --census-cycles 8
```

## 回归检查

- [列投影与有序归约](column-valid.log) 开启着色器验证后通过，覆盖 55 种格式、221 个 BF16 输出缓冲区。包含 16 组等于 16 核时的原内核选择，以及第二段从列偏移 512 写入的双行对照。
- [Qwen4 逐位模式](qwen4-exact.log) 和 [着色器验证](qwen4-valid.log) 通过。
- [内核选择](selection.log) 的 23 种设备、8,533 组记录和 3,606 条管线通过。[CPU 线性计划](linear.log) 和架构检查通过。未运行全量 make check。

[已发给维护者的复测结果与基线问题](https://github.com/paperniuk/splash/pull/166#issuecomment-7760547145)
