#!/bin/bash
set -euo pipefail
# Run from the checkout with a prepared experiment directory.
src="$(cd "$(dirname "$0")" && pwd)"
base="${1:?scratch directory}"
u="$base/u"
flags=(-std=c++20 -O2 -Wall -Wextra -Werror -I"$u/runtime" -I"$u/dev" -Idev -mmacosx-version-min=26.4)
xcrun -sdk macosx clang++ "${flags[@]}" -I"$u/runtime/ops" -DSPLASH_Q_TRIAL -c \
  "$base/uf/runtime/ops/LinearGguf.cpp" -o "$src/upstream-trial.o"
xcrun -sdk macosx clang++ "${flags[@]}" -fobjc-arc "$src/upstream.mm" "$src/upstream-trial.o" \
  "$u/build/engine/libsplash.a" -framework Foundation -framework Metal -framework IOKit -framework IOSurface \
  -framework AVFoundation -framework CoreMedia -framework CoreVideo -o "$src/upstream"
