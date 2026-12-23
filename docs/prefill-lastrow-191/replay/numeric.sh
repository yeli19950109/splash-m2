set -eu
cd "$(dirname "$0")"
source ./models.sh
model=$SC
if [ "$2" = OU ]; then model=$OU; fi
out="$1/$2-$3"
mkdir -p "$out"
args=()
for n in $4; do args+=(--window "$((n+8)):8"); done
exec "./$1/probe" "$1/splash.metallib" "$model" "tokens$3.bin" "$out/t" "${args[@]}" --kv-format int8 --state-format fp32 --activations bf16 --expert-memory off --ple-memory 256M --weights auto
