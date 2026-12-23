#!/bin/bash
set -e
d="$PWD/build/m2max-166"
GGUF_PROJECTION_ONLY=ordered build/engine-tests/gguf-projection build/splash.metallib > "$d/ordered-test.log" 2>&1
tail -2 "$d/ordered-test.log"
MTL_SHADER_VALIDATION=1 GGUF_PROJECTION_ONLY=ordered,column build/engine-tests/gguf-projection build/splash.metallib > "$d/column-test.log" 2>&1
tail -3 "$d/column-test.log"
build/engine-tests/qwen4-kernels build/splash.metallib bitwise > "$d/bitwise.log" 2>&1
tail -1 "$d/bitwise.log"
MTL_SHADER_VALIDATION=1 build/engine-tests/qwen4-kernels build/splash.metallib > "$d/qwen.log" 2>&1
tail -1 "$d/qwen.log"
SPLASH_TEST_FORMATS=q4k,q6k,iq4xs build/engine-tests/gguf-moe build/engine-tests/production-and-test.metallib > "$d/moe.log" 2>&1
tail -1 "$d/moe.log"
