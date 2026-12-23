#!/bin/bash
set -euo pipefail
T="$(cd "$(dirname "$0")" && pwd)"
export Q_SCHEDULE="a512 b512 b2048 a2048 a128 b128"
for part in first second; do
 if [[ $part == first ]]; then sizes="256 390 509 512 1024 2048 4096"; order="A B B A"; else sizes="4096 2048 1024 512 509 390 256"; order="B A A B"; fi
 for n in $sizes; do for mode in $order; do Q_SCHEDULE+=" $mode$n"; done; done
done
for item in "$@"; do
 variant=${item%-*}
 case ${item#*-} in
 sc) model="$SC_ROOT";;
 open) model="$OPEN_ROOT";;
 *) exit 2;;
 esac
 echo "$item start $(date +%T)"
 "$T/$variant-pair" "$T/$variant.metallib" "$model" --prompt-tokens 4096 --cycles 4 --answer-tokens 256 --widths 1 --kv-format int8 --state-format fp32 --activations bf16 --expert-memory off --ple-memory 256M --weights auto --step-rows 8 --verify-rows all --warmups off --attribute off > "$T/$item${SUFFIX:-}.log" 2>&1 || { tail -10 "$T/$item${SUFFIX:-}.log"; exit 1; }
 tail -1 "$T/$item${SUFFIX:-}.log"
done
