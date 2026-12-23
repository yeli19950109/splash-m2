#!/bin/bash
set -euo pipefail
# Run from Splash's root after the production CPU library has been built.
src="$(cd "$(dirname "$0")" && pwd)"
xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev \
  -mmacosx-version-min=26.4 -fobjc-arc "$src/check.mm" build/engine/libsplash.a \
  -framework Foundation -framework Metal -framework IOKit -framework IOSurface -framework AVFoundation \
  -framework CoreMedia -framework CoreVideo -o "$src/check"
