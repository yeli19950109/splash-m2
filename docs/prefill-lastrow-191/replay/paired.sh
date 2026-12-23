set -eu
cd "$(dirname "$0")"
source ./models.sh
model=$SC
if [ "$2" = OU ]; then model=$OU; fi
export LENGTHS="$3"
exec "./$1/paired" "$1/splash.metallib" "$model" --prompt "tokens${4:-1}.txt" --prompt-tokens 16384 --cycles 1 --widths 1 --kv-format int8 --state-format fp32 --activations bf16 --expert-memory off --ple-memory 256M --weights auto --verify-rows all --warmups off --attribute off
