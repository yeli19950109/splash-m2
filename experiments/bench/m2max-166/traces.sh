#!/bin/bash
set -e
d="$PWD/build/m2max-166"
model=("$HOME"/Library/Application\ Support/Splash/models/.resolved/d59f*)
for mode in chat counting two draft; do
  case "$mode" in
    chat) opts=(--prompt chat --cycles 48 --plain 1);;
    counting) opts=(--prompt counting --cycles 128 --plain 1);;
    two) opts=(--prompt chat --cycles 48 --plain 2);;
    draft) opts=(--prompt chat --cycles 16);;
  esac
  for i in {1..120}; do
    if ! pgrep -x 'decode-profile|trace-base|trace-fixed' >/dev/null; then break; fi
    sleep 2
  done
  if pgrep -x 'decode-profile|trace-base|trace-fixed' >/dev/null; then echo GPU-busy; exit 1; fi
  log="$d/runs/combined-$mode-tokens.log"
  "$d/trace-combined" build/splash.metallib "$model" --widths 1 --kv-format int8 --prompt-tokens 2048 --verify-rows all --attribute off --activations bf16 "${opts[@]}" > "$log" 2>&1
  awk '/^begin-trace/{show=1} /^trace-token/ && show{print $2}' "$log" > "$d/runs/combined-$mode.ids"
  grep 'output digest' "$log"
  cmp "build/pr166-fix/runs/base-$mode.ids" "$d/runs/combined-$mode.ids" || echo "Different from upstream for $mode"
  wc -l "$d/runs/combined-$mode.ids"
done
