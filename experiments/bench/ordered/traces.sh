#!/bin/bash
set -e
cd /Users/USER/mac/splash-m2/build/ordered
model=("$HOME"/Library/Application\ Support/Splash/models/.resolved/d59f*)
for v in base k4; do
  (cd "$v" && xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev -mmacosx-version-min=26.4 -fobjc-arc dev/benchmarks/trace.mm build/engine/metal/MetalBackendInstrumented.o build/engine/model/RuntimeInstrumented.o build/engine/libsplash.a -framework Foundation -framework Metal -framework IOKit -framework IOSurface -o build/engine-tests/trace)
done
for mode in chat counting two; do
  case "$mode" in
    chat) opts=(--prompt chat --cycles 48 --plain 1);;
    counting) opts=(--prompt counting --cycles 128 --plain 1);;
    two) opts=(--prompt chat --cycles 48 --plain 2);;
  esac
  for v in base k4; do
    "$v/build/engine-tests/trace" "$v/build/splash.metallib" "$model" --widths 1 --kv-format int8 --prompt-tokens 2048 --verify-rows all --attribute off --activations bf16 "${opts[@]}" > "runs/$v-$mode-tokens.log" 2>&1
    awk '/^begin-trace/{show=1} /^trace-token/ && show{print $2}' "runs/$v-$mode-tokens.log" > "runs/$v-$mode.ids"
    grep 'output digest' "runs/$v-$mode-tokens.log"
  done
  cmp "runs/base-$mode.ids" "runs/k4-$mode.ids" && wc -l "runs/k4-$mode.ids"
done
