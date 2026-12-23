#!/bin/bash
set -eu
for v in single all; do
  flags=""
  if [ "$v" = all ]; then flags="-DLANE_CONTROL=1"; fi
  xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$v/runtime" -I"$v/dev" -I"$v/dev/benchmarks" -mmacosx-version-min=26.4 -fobjc-arc $flags control.mm "$v/build/engine/libsplash.a" -framework Foundation -framework Metal -framework IOKit -framework IOSurface -framework AVFoundation -framework CoreMedia -framework CoreVideo -o "$v-control"
done
for cfg in "single q4k q6k q4k" "single q4k q6k q80" "all q4k q5k q80" "all q4k q6k q80" "all q5k q6k q80"; do
  set -- $cfg
  label="check-$1-$2-$3-$4"
  echo "$label"
  CHECK_PICK=1 "./$1-control" "$1/build/splash.metallib" 35b 40 "$2" "$3" "$4" > "$label.log" 2>&1 || { tail -5 "$label.log"; exit 1; }
  grep -E 'variant|bitwise' "$label.log"
done
