# PR #166 有序归约实验

2026-12-14 · 38 核 M2 Max · Qwen4-35B-A3B Q4_K_M · INT8 KV · BF16 激活

## 单 token 解码

固定 2,048 token 提示词，每轮 48 个计时周期。用每轮融合 GPU 周期的中位数取四轮均值，吞吐为 1,000 除以平均毫秒数。交叉顺序为 ABCCBA、CABBAC。A 为 1.8.1 上游，B 为 #166，C 为本地原型。两次先导试验和后续逐 token 追踪未计入性能统计。

| 版本 | 四轮中位数（ms） | 平均（ms） | GPU tok/s | 相对上游 | 下投影（ms） | 48 token 摘要 |
|---|---|---:|---:|---:|---:|---|
| A · 26030393 | 18.76 / 19.77 / 19.23 / 19.64 | 19.35 | 51.68 | — | 2.934 | 757939e8e98e3185 |
| B · efeab6e1 | 17.08 / 18.19 / 17.55 / 18.06 | 17.72 | 56.43 | +9.2% | 1.504 | c622f808532dcfa9 |
| C · 四路有序归约 | 17.54 / 18.39 / 18.06 / 17.69 | 17.92 | 55.80 | +8.0% | 1.287 | 757939e8e98e3185 |

原型保留约 87% 的观测吞吐增益。B 和 C 相差 0.20 ms，小于各自的轮间波动。下投影耗时来自每轮 8 次 census 回放，统计每周期 81 次调用。回放耗时不能直接相加来预测整轮速度。[原始日志](runs/) · [统计明细](timings.txt)

## 实现与数值边界

原 #166 的 Split-K 按分区序号合并部分和。分区数增加时，每个部分和覆盖的乘积发生变化。即使线程组的完成顺序不会影响结果，FP32 加法的舍入点仍然会变化。第 7 个 token 是原测试中首次观测到的选词差异，数值可能更早就已不同。

C 恢复上游的通用分区策略。对 Apple7/8 网格较窄、K 为 1,024 的整数倍、原先不跨线程组切分的 HyperLow 列投影，C 用一个独立 Metal 入口。每个线程组计算 8 列，每列仍有上游的 8 个部分和。4 个 SIMD lane 各自计算一组 32 项点积，按原次序依次相加，最后依次合并 8 个部分和。其他路径沿用上游。该设计只验证了本轮硬件和用例，未验证其他 GPU、编译器或所有模型。

## 补丁和回归验证

两份补丁按基线二选一，均已通过 git apply --check。尚未修改 PR 分支。

- [对当前 #166 的替换补丁](ordered-vs-166.patch) 先撤回 #166 的通用分区策略和相关测试基线，再加入有序实现和新测试。
- [对 26030393 的独立补丁](ordered-vs-26030393.patch) 只含新增内核、调度和回归测试。

新增测试用同一块 GPU 强制选择两个计算网格，对 256 × 8192 投影的 BF16 输出缓冲区逐字节比较，涵盖 55 种权重格式、稠密与稀疏输入、1 与 2 行。[普通模式](exact.log)和[着色器验证](validation.log)均通过 220 组。另通过 [Qwen4 bitwise](qwen4.log)。复测命令如下。

```sh
make -j8 build/engine-tests/gguf-projection build/engine-tests/qwen4-kernels build/engine-tests/decode-profile
GGUF_PROJECTION_ONLY=ordered build/engine-tests/gguf-projection build/splash.metallib
MTL_SHADER_VALIDATION=1 GGUF_PROJECTION_ONLY=ordered build/engine-tests/gguf-projection build/splash.metallib
build/engine-tests/qwen4-kernels build/splash.metallib bitwise
build/engine-tests/decode-profile build/splash.metallib "$MODEL_ROOT" \
  --widths 1 --kv-format int8 --prompt-tokens 2048 --cycles 48 --verify-rows all \
  --attribute off --census on --census-cycles 8 --activations bf16 --plain 1
```

[单独追踪 token ID](trace.log) 时，聊天 48 个、计数 128 个和双行解码 48 个，共 224 个计时 token 与 A 完全相同，包括原本分歧的第 7 个 token（10776）。[内核比对](identity.log) 显示原有 6,209 个 Metal 内核全部相同，唯一新增项为 `gguf_column_l_ordered`。
