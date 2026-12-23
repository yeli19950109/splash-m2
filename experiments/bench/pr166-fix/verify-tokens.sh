#!/bin/bash
set -e
d="/Users/USER/mac/splash-m2/build/pr166-fix"
cd "$d"
model=("$HOME"/Library/Application\ Support/Splash/models/.resolved/d59f*)
for v in base fixed; do
  wd="$d/base"
  if [ "$v" = fixed ]; then wd="/Users/USER/.codex/worktrees/splash-181-columns/splash-m2"; fi
  (cd "$wd" && xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev -Idev/benchmarks -mmacosx-version-min=26.4 -fobjc-arc "$d/trace.mm" build/engine/metal/MetalBackendInstrumented.o build/engine/model/RuntimeInstrumented.o build/engine/libsplash.a -framework Foundation -framework Metal -framework IOKit -framework IOSurface -o "$d/trace-$v")
done
for mode in chat counting two draft; do
  case "$mode" in
    chat) opts=(--prompt chat --cycles 48 --plain 1);;
    counting) opts=(--prompt counting --cycles 128 --plain 1);;
    two) opts=(--prompt chat --cycles 48 --plain 2);;
    draft) opts=(--prompt chat --cycles 16);;
  esac
  for v in base fixed; do
    wd="$d/base"
    if [ "$v" = fixed ]; then wd="/Users/USER/.codex/worktrees/splash-181-columns/splash-m2"; fi
    "$d/trace-$v" "$wd/build/splash.metallib" "$model" --widths 1 --kv-format int8 --prompt-tokens 2048 --verify-rows all --attribute off --activations bf16 "${opts[@]}" > "runs/$v-$mode-tokens.log" 2>&1
    awk '/^begin-trace/{show=1} /^trace-token/ && show{print $2}' "runs/$v-$mode-tokens.log" > "runs/$v-$mode.ids"
    test -s "runs/$v-$mode.ids"
    grep 'output digest' "runs/$v-$mode-tokens.log"
  done
  cmp "runs/base-$mode.ids" "runs/fixed-$mode.ids"
  wc -l "runs/fixed-$mode.ids"
done
