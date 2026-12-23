#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
build_variant() {
 local dir="$1";shift
 (cd "$dir" && make -j6 METAL="xcrun --no-cache -sdk macosx metal" METALLIB="xcrun --no-cache -sdk macosx metallib" all verify-build-identity build/engine-tests/{decode-profile,execution-plans} "$@") > "$dir-final.log" 2>&1 || { tail -14 "$dir-final.log"; return 1; }
 (cd "$dir" && build/engine-tests/execution-plans) > "$dir-execution.log" 2>&1
 echo "$(date +%T) $dir built"
}
echo "$(date +%T) compile"
build_variant trial build/engine-tests/{gguf-moe,kernel-selection,production-and-test.metallib} & a=$!
build_variant candidate & b=$!
wait "$a"
wait "$b"
echo "$(date +%T) tests"
(cd trial && build/engine-tests/kernel-selection dev/tests/engine/kernel_selection_golden.txt) > trial-selection.log 2>&1 & selection=$!
(cd trial && SPLASH_TEST_FORMATS=q4k,q5k,q80 build/engine-tests/gguf-moe build/engine-tests/production-and-test.metallib) > trial-gpu.log 2>&1 & gpu=$!
wait "$selection"
wait "$gpu"
echo "$(date +%T) passed"
