set -eu
d=../$1
p=build/probe
mkdir -p "$p/runtime/model" "$p/dev/benchmarks"
cp runtime/model/Runtime.cpp runtime/model/RuntimeInstrumentation.hpp "$p/runtime/model"
cp dev/benchmarks/teacher_logits.mm "$p/dev/benchmarks/"
(cd "$p" && patch -s -p1 < ../../../probe.patch)
xcrun -sdk macosx clang++ -std=c++20 -O3 -Wall -Wextra -Werror -I"$p/runtime" -Iruntime -mmacosx-version-min=26.4 -DSPLASH_RUNTIME_INSTRUMENTATION=1 -c "$p/runtime/model/Runtime.cpp" -o "$d/Probe.o"
xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$p/runtime" -Iruntime -Idev -mmacosx-version-min=26.4 -fobjc-arc "$p/dev/benchmarks/teacher_logits.mm" "$d/Probe.o" "$d/libsplash.a" -framework Foundation -framework Metal -framework IOKit -framework IOSurface -framework AVFoundation -framework CoreMedia -framework CoreVideo -o "$d/probe"
