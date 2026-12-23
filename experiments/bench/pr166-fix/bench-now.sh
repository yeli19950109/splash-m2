#!/bin/bash
set -e
d="/Users/USER/mac/splash-m2/build/pr166-fix"
cd "$d"
model=("$HOME"/Library/Application\ Support/Splash/models/.resolved/d59f*)
for v in base-1 fixed-1 fixed-2 base-2; do
  wd="$d/base"
  if [[ "$v" == fixed* ]]; then wd="/Users/USER/.codex/worktrees/splash-181-columns/splash-m2"; fi
  echo "$v $(date)"
  "$wd/build/engine-tests/decode-profile" "$wd/build/splash.metallib" "$model" --widths 1 --kv-format int8 --prompt-tokens 2048 --cycles 48 --verify-rows all --attribute off --census on --census-cycles 8 --activations bf16 --plain 1 > "runs/$v.log" 2>&1
  grep -E 'output digest|median fused gpu|^gguf_column_l' "runs/$v.log"
done
