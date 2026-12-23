#!/bin/bash
set -euo pipefail
: "${T:?Set T to the existing scratch directory}"
export Q_SCHEDULE="b512 a512 a2048 b2048"
for n in 512 2048 2048 512; do
 if [[ "$n" = 512 ]]; then order="B A A B A B B A"; else order="B A A B"; fi
 for mode in $order; do Q_SCHEDULE+=" $mode$n"; done
done
for item in "$@"; do
 variant=${item%-*}
 case ${item#*-} in
 sc) model="$SC_ROOT";;
 open) model="$OPEN_ROOT";;
 *) exit 2;;
 esac
 echo "$item log start $(date +%T)"
 "$T/$variant-logs" "$T/$variant.metallib" "$model" --prompt "$T/log-512.ids,$T/log-2048.ids" --prompt-tokens 2048 --cycles 4 --answer-tokens 256 --widths 1 --kv-format int8 --state-format fp32 --activations bf16 --expert-memory off --ple-memory 256M --weights auto --step-rows 8 --verify-rows all --warmups off --attribute off > "$T/$item-log.log" 2>&1 || { tail -10 "$T/$item-log.log"; exit 1; }
 tail -1 "$T/$item-log.log"
done
