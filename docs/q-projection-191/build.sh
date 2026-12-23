#!/bin/bash
# Use a prepared T and the unmodified build/metal from bc2cf783.
set -euo pipefail
: "${T:?Run prepare.sh first with the same T}"
D="$(cd "$(dirname "$0")" && pwd)"
export T
test -s build/metal/shared/gguf_linear_mma.air
test -s build/host-step.metallib
cp build/host-step.metallib "$T/"
cp "$D"/tools/{run.sh,harness.py,inject.py,pair.inc,check.mm,upstream.mm,build-check.sh,build-upstream.sh} "$T/"
mkdir -p "$T/uf/runtime/ops"
cp "$D/tools/extra.metal" "$T/uf/"
git show 8f16763dc3132197ef78996775fc096e8059a009:runtime/ops/LinearGguf.cpp > "$T/uf/runtime/ops/LinearGguf.cpp"
git -c core.fsmonitor=false -C "$T/uf" apply "$D/tools/upstream-ab.patch"
for tag in m a u; do
    make -j8 -C "$T/$tag" build/engine/libsplash.a build/engine/model/RuntimeInstrumented.o build/engine/metal/MetalBackendInstrumented.o
done
bash "$D/tools/qbuild.sh"
xcrun -sdk macosx clang++ -std=c++20 -O3 -Wall -Wextra -Werror -I"$T/u/runtime" -I"$T/u/runtime/ops" \
  -mmacosx-version-min=26.4 -DSPLASH_Q_TRIAL=1 -c "$T/uf/runtime/ops/LinearGguf.cpp" -o "$T/uf/LinearGguf.o"
bash "$D/tools/harness.sh"
xcrun --no-cache -sdk macosx metal -std=metal4.0 -O3 -Wall -Wextra -Werror -I"$T/u/runtime" \
  -mmacosx-version-min=26.4 -c "$T/uf/extra.metal" -o "$T/uf/extra.air"
bash "$D/tools/metal.sh" start
bash "$D/tools/metal.sh" upstream
bash "$T/build-check.sh"
bash "$T/build-upstream.sh" "$T"
for k in m a; do "$T/check" "$T/$k.metallib" > "$T/$k-kernel.log"; done
"$T/upstream" "$T/u.metallib" > "$T/u-kernel.log"
