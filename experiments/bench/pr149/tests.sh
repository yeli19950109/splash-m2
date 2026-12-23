#!/bin/bash
set -e
out="$PWD/build/pr149"
v=$1
if [ "$v" != merge ]; then cd "$out/$v"; fi
for t in "${@:2}"; do
  echo "$(date) $v $t"
  case "$t" in
    kernel-selection) args=(--library build/splash.metallib dev/tests/engine/kernel_selection_golden.txt);;
    gguf-moe|gguf-projection) args=(build/engine-tests/production-and-test.metallib);;
    q8-flash-attention) args=(build/engine-tests/q8-attention.metallib);;
    bitwise) args=(build/splash.metallib bitwise);;
    *) args=(build/splash.metallib);;
  esac
  log="$out/$v-$t.log"
  if [ "$t" = bitwise ]; then unset MTL_SHADER_VALIDATION; else export MTL_SHADER_VALIDATION=1; fi
  build/engine-tests/${t/bitwise/qwen4-kernels} "${args[@]}" > "$log" 2>&1 || { tail -8 "$log"; echo FAILED; continue; }
  tail -1 "$log"
done
