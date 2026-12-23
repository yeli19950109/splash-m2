set -eu
mkdir -p ../results
name=$1; a=$2; b=$3; shift 3
build/engine-tests/attention-sweep "../$a/sweep.metallib" --compare-metallib "../$b/sweep.metallib" --shapes q4 --kv-format int8 "$@" >"../results/$name.json" 2>"../results/$name.log" || { tail -8 "../results/$name.log"; exit 1; }
tail -2 "../results/$name.log"
