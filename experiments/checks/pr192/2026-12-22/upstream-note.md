I tested #192 at 18360247 on a 38-core M2 Max with macOS 27.4 and Xcode 27.3. The validation run of `muse-glimmer-image-rows` skipped its only case because the validator could not compile `gguf_prefill_q41_dense`. Running the same binary with `MTL_SHADER_VALIDATION=0` exercised both the single command and the split inside the image. Both had a worst row error of 0.00207 against the 0.01 bound and zero misplaced positions.

Would you be interested in a two-line change to dev/native.mk that keeps the validation run and also runs this test on the ordinary pipeline? I tested it on top of 18360247.

I also reproduced the kernel-memory-check failure in CI run 115. If you still need a separate fix for the 1.9.0 branch, I have a patch that keeps the sparse tile unchanged and teaches the checker to follow packed and shuffled page addresses. All 4,658 kernels and the three checker tests passed locally. I saw that 55ec2a32 already addressed this on m1-port191.
