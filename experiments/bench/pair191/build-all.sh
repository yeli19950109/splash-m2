#!/bin/bash
set -eu
run_build(){
  local name=$1
  shift
  echo "$(date +%T) start $name"
  (cd "$name" && make -j8 METAL="xcrun --no-cache -sdk macosx metal" METALLIB="xcrun --no-cache -sdk macosx metallib" "$@") > "$name-build.log" 2>&1 || { tail -16 "$name-build.log"; exit 1; }
  echo "$(date +%T) done $name"
}
run_build old build/engine-tests/decode-profile
run_build narrow build/engine-tests/decode-profile
run_build trial all verify-build-identity build/engine-tests/{decode-profile,execution-plans,kernel-selection,production-and-test.metallib,gguf-moe}
