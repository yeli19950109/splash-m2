#!/bin/bash
set -e
d="/Users/USER/mac/splash-m2/build/pr166-fix"
cd "/Users/USER/.codex/worktrees/splash-181-columns/splash-m2"
test build/engine-tests/gguf-projection -nt dev/tests/engine/gguf_projection_test.mm
GGUF_PROJECTION_ONLY=ordered build/engine-tests/gguf-projection build/splash.metallib > "$d/exact.log" 2>&1
tail -2 "$d/exact.log"
MTL_SHADER_VALIDATION=1 GGUF_PROJECTION_ONLY=ordered,column build/engine-tests/gguf-projection build/splash.metallib > "$d/validation.log" 2>&1
tail -4 "$d/validation.log"
build/engine-tests/qwen4-kernels build/splash.metallib bitwise > "$d/qwen4-bitwise.log" 2>&1
tail -1 "$d/qwen4-bitwise.log"
MTL_SHADER_VALIDATION=1 build/engine-tests/qwen4-kernels build/splash.metallib > "$d/qwen4-validated.log" 2>&1
tail -1 "$d/qwen4-validated.log"
