#!/bin/bash
set -e
d="$PWD/build/m2max-166"
model=("$HOME"/Library/Application\ Support/Splash/models/.resolved/d59f*)
for item in "$@"; do
  mode=${item%%-*}
  v=${item#*-}
  v=${v%%-*}
  wd="$d/$v"
  if [ "$v" = combined ]; then wd="$PWD"; fi
  case "$mode" in
    plain) opts=(--plain 1);;
    draft) opts=(--prompt chat);;
    rows16) opts=(--step-rows 16);;
    two) opts=(--plain 2);;
    *) exit 2 ;;
  esac
  for i in {1..90}; do
    if ! pgrep -x 'decode-profile|trace-base|trace-fixed|trace-before|trace-combined' >/dev/null; then break; fi
    sleep 3
  done
  if pgrep -x 'decode-profile|trace-base|trace-fixed|trace-before|trace-combined' >/dev/null; then echo GPU-busy; exit 1; fi
  echo "$item $(date)"
  log="$d/runs/$item.log"
  "$wd/build/engine-tests/decode-profile" "$wd/build/splash.metallib" "$model" --widths 1 --kv-format int8 --prompt-tokens 2048 --cycles 48 --verify-rows all --attribute off --census on --census-cycles 8 --activations bf16 "${opts[@]}" > "$log" 2>&1 || { tail -10 "$log"; exit 1; }
  grep -E 'output digest|median fused gpu|^gguf_column_l|^moe_expert_gguf_mma_m8_.*gate_up|^moe_gather_rows' "$log"
done
