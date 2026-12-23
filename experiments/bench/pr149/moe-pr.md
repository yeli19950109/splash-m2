This isolates the single-row MoE work from #149 on top of `26030393`. It is independent of the column Split-K change. The original M1 Pro report showed that disabling lane pairing alone still exposed that GPU to a slower shared gate/up kernel.

The new pass is selected for a single decode row on a 38-core Apple8 with one shared slice, matching gate/up formats per expert, and Q4_K, Q6_K or IQ4_XS weights. It reads the input directly. Each lane pair sums consecutive weight groups in their original order. The decode warmup treats this row count separately so the pipeline is prepared ahead of use.

All existing Metal entry points keep their original code and bindings. M1 GPUs, other GPU sizes, missing core counts, prefills and multi-row decode stay on the prior paths. This leaves the two-row work in #163 separate.

### Measurement

On a 38-core M2 Max with 64 GB and Qwen4-35B-A3B Q4_K_M (OpenUncensored GGUF), the 40 gate/up calls in a B1 plain cycle took **2.107 → 1.595 ms** in the fused census (−24.3%). The 40 `moe_gather_rows` calls disappeared. Total fused GPU cycle time moved from 18.655 to 18.180 ms (−2.5%). Both builds returned `757939e8e98e3185` in both runs.

I ran base, #166, this change, this change, #166, base. Here I compare only the independent base (18.55, 18.76 ms) and this PR (18.41, 17.95 ms), using the mean of each build's two run medians. The whole-cycle difference is small relative to run-to-run variation.

```sh
build/engine-tests/decode-profile build/splash.metallib "$MODEL_ROOT" \
  --widths 1 --kv-format int8 --prompt-tokens 2048 --cycles 48 \
  --verify-rows all --attribute off --census on --census-cycles 8 \
  --activations bf16 --plain 1
```

I kept the old multi-row optimization out. At 16 verification rows the isolated in-place port measured 41.86 ms against 41.45 ms on the base (ABBA, identical digests).

### Checks

- `kernel_identity.py --match '*'` found all 6,209 existing kernels identical and one new kernel, `moe_expert_gguf_mma_m8_paired_gate_up`.
- `kernel-selection` passed all 8,533 groups, including warmup and decode classes on 23 simulated devices. `execution-plans`, architecture and diff checks passed.
- `SPLASH_TEST_FORMATS=q4k,q6k,iq4xs gguf-moe` passed without shader validation.
- The four new paired vs gathered cases passed bitwise in a focused run with `MTL_SHADER_VALIDATION=1`, including mixed routed/shared formats. The full shader-validation suite stops in `gguf_moe_test_partial` before these cases on this Mac. I reproduced the same device compilation error on the unmodified base.

I would welcome confirmation from another 38-core M2 Max. The gate/up timing is the primary result. I have no evidence of a multi-request or DFlash2 throughput gain here.
