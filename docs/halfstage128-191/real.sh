set -eu
: "${MODEL_ROOT:?Point MODEL_ROOT at an installed Qwen4 35B model directory}"
export HALF_AB="${HALF_AB:-ABABBABAABBAAB}"
build/pair build/pair.metallib "$MODEL_ROOT" --prompt-tokens 4096 --cycles 32 --answer-tokens 512 --widths 1 --kv-format int8 --state-format fp32 --activations bf16 --expert-memory off --ple-memory 256M --weights auto --step-rows 8 --verify-rows all --warmups off --attribute off
