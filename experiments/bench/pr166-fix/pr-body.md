This isolates the narrow hyper-connection down projection from #149 on Apple7/8. The previous version of this PR (`efeab6e1`) changed the FP32 reduction order and diverged from the base at timed token 7. This revision restores the upstream column partition policy and its selection goldens.

### How it works

When the original grid has fewer threadgroups than GPU cores, `gguf_column_l_ordered` covers eight output columns per threadgroup. Four lanes calculate consecutive 32-input dot products for each column. Each simdgroup adds those products in the original order, and the first simdgroup combines the same eight partial sums as `gguf_column_l`. The kernel uses one threadgroup per output tile and no cross-threadgroup scratch.

Only unsplit one- or two-row HyperLow projections with K divisible by 1,024 can take this path. Apple9+, wider grids, explicit K partitions, uneven intervals and other epilogues keep their original dispatches.

### Numerical checks

With `90243000`, the original 48-token chat trace matches `26030393` token for token. Both now emit ID `10776` at timed token 7 and finish with digest `757939e8e98e3185`. The earlier revision emitted `60552` there.

I compared the retained token IDs in separate instrumented runs using the same GGUF, INT8 KV, BF16 activations and a 2,048-token prompt. All four traces matched.

| B1 workload | Token IDs checked | Digest on both builds |
| --- | ---: | --- |
| Chat, plain one row | 48 | `757939e8e98e3185` |
| Counting, plain one row | 128 | `26cd60288ac89c10` |
| Chat, plain two rows | 48 | `44fc80090e85b611` |
| Chat, DFlash2, 16 cycles | 34 | `dbedd3de6dee3543` |

### Performance on the 38-core M2 Max

On the final revision I measured **52.83 → 56.71 GPU tok/s (+7.3%)**. The four B1 runs followed A B B A order, with A = `26030393` and B = `90243000`. All four runs returned the same output digest. The throughput is 1,000 divided by the mean of the two run medians, in milliseconds.

| Build | Fused cycle medians (ms) | Mean (ms) | 81 low projections per cycle (ms, census) |
| --- | --- | ---: | ---: |
| Base | 18.81, 19.05 | 18.930 | 2.857 |
| Ordered | 17.80, 17.47 | 17.635 | 1.307 |

I used Qwen4-35B-A3B Q4_K_M (OpenUncensored GGUF), 64 GB and one request. Each timing is the median fused GPU cycle over 48 cycles. The result describes plain single-token decoding. Multi-row speculative verification usually takes a different path.

```sh
build/engine-tests/decode-profile build/splash.metallib "$MODEL_ROOT" \
  --widths 1 --kv-format int8 --prompt-tokens 2048 --cycles 48 \
  --verify-rows all --attribute off --census on --census-cycles 8 \
  --activations bf16 --plain 1
```

### Regression coverage

- `GGUF_PROJECTION_ONLY=ordered` compares the two grids on the same GPU. All 220 BF16 output buffers matched byte for byte (55 formats × dense and sparse inputs × 1 and 2 rows). The test also checks fallback for K = 2,304, explicit splits and simulated Apple9 dispatch.
- `gguf-projection` passed the column and ordered sections with Metal shader validation. `qwen4-kernels` passed with validation and separately in bitwise mode.
- `kernel_identity.py --match '*'` found all 6,209 existing kernels unchanged and only one new entry point, `gguf_column_l_ordered`.
- `kernel-selection --library` passed all 8,533 original golden groups across 23 simulated devices. The 3,606 pipelines referenced by the plans were present. `linear-plan --cpu`, the architecture check and `git diff --check` passed.

The hardware measurements are from one M2 Max. I haven't tested other Apple7/8 Macs directly.

<details>
<summary>Original #149 commit attribution and comparison with the 1.8.1 norm</summary>

### Which part of #149 helped?

The third commit, `abc56339`, produced the largest single-token gain. I built each cumulative revision of #149 and ran them in A B C D D C B A order. Each entry is the mean of two run medians in GPU ms per cycle.

| Revision | Plain B1 | DFlash2 B1 | Plain `gguf_column_l` |
| --- | ---: | ---: | ---: |
| A · `353e4daf` | 19.53 | 33.04 | 2.77 |
| B · `0bf5035c` | 19.26 | 32.19 | 2.76 |
| C · `13124e0d` | 19.90 | 33.27 | 2.76 |
| D · `abc56339` | 17.34 | 32.50 | 1.33 |

Plain GPU throughput went from 51.2 to 57.7 tok/s (+12.6% in this rerun, versus +15.6% in the original measurement). All eight plain digests matched, as did the eight drafted digests within their mode. The first two commits improved some MoE timings, with little separation in plain fused time. An attention correctness test ran alongside part of this historical sweep, so small differences are inconclusive.

I also tried the old staged norm inside 1.8.1. Its combined norm passes took about 0.69 ms per plain cycle against 0.40 ms for upstream's per-stream version. This PR keeps the upstream norm.

</details>
