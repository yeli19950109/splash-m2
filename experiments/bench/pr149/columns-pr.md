This takes the column partition rule out of #149. On Apple7/8, narrow one- and two-row projections can split K into up to eight partitions of at least 512 inputs. A 38-core M2 Max selects four partitions for Qwen4's 256 × 8192 BF16 projection and leaves a 2048-column Q4_K projection whole.

The production change is confined to `KernelCalibration.hpp`. All 6,209 Metal kernels match `26030393` under `kernel_identity.py --match '*'`. The shared column shaders, threadgroup sizes, float kernels and MoE are unchanged.

### 1.8.1 on a 38-core M2 Max

I measured 53.60 → 57.54 tok/s (+7.3%) in plain single-token GPU throughput. The two run medians were 18.55 and 18.76 ms on the base, 17.29 and 17.47 ms with this patch. The 81 `gguf_column_l` calls in a cycle fell from 2.87 to 1.61 ms in the fused census. I ran base, Split-K, separate MoE experiment, separate MoE experiment, Split-K, base. Each build contains only its own change.

**Numerical behavior.** The K partitions change the FP32 reduction order. Each build reproduced its own plain output digest in both runs, but the two builds differ (`757939e8e98e3185` vs `c622f808532dcfa9`). The column accuracy tests passed. A separate token trace reproduced both digests. The first six timed tokens match. Token 7 differs (base ID `10776`, patch ID `60552`). This establishes where the generated sequences diverge, but does not establish the first differing logit.

I used Qwen4-35B-A3B Q4_K_M (OpenUncensored GGUF), 64 GB, one request, and the following profile. For DFlash2 I omitted `--plain 1`.

```sh
build/engine-tests/decode-profile build/splash.metallib "$MODEL_ROOT" \
  --widths 1 --kv-format int8 --prompt-tokens 2048 --cycles 48 \
  --verify-rows all --attribute off --census on --census-cycles 8 \
  --activations bf16 --plain 1
```

A separate 16-cycle DFlash2 check gave 31.58 vs 31.55 ms per cycle with matching digests. The eight-row verify workload didn't use the column path. I saw no measurable gain there.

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

### Checks

- `kernel-selection` passed all 8,533 groups across 23 simulated devices. The 259 updated hashes are Apple7/8 only. All 5,565 Apple9+ hashes match the base.
- `linear-plan --cpu`, including new 32-core Apple7 and 38-core Apple8 partition checks, passed.
- `gguf-projection` with `GGUF_PROJECTION_ONLY=column,split-visibility` passed under Metal shader validation, including the FP64 reference checks for 55 column formats.
- `qwen4-kernels` passed under shader validation and in its separate bitwise mode. The architecture check and `git diff --check` passed.

