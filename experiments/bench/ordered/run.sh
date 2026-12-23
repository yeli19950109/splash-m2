#!/bin/bash
set -e
cd /Users/USER/mac/splash-m2/build/ordered
model=( "$HOME"/Library/Application\ Support/Splash/models/.resolved/d59f* )
mkdir -p runs
for n in "$@"; do
  type=${n%%-*}
  dir=${n#*-}
  dir=${dir%%-*}
  [ "$dir" != merge ] || dir=../..
  args=()
  case "$type" in
    plain) args+=(--plain 1);;
    draft) ;;
    rows16) args+=(--step-rows 16);;
    long) args+=(--prompt-tokens 4096);;
    wide) args+=(--widths 2);;
  esac
  echo "Starting $n $(date)"
  "$dir/build/engine-tests/decode-profile" "$dir/build/splash.metallib" "$model" --widths 1 --kv-format int8 --prompt-tokens 2048 --cycles 48 --verify-rows all --attribute off --census on --census-cycles 8 --activations bf16 "${args[@]}" > "runs/$n.log" 2>&1 || { tail -10 "runs/$n.log"; exit 1; }
  grep -Ei 'median fused|cycle.*fused|digest|tok/s' "runs/$n.log" | tail -5
done
