#!/bin/bash
set -euo pipefail
: "${T:?Set T to the existing scratch directory}"
D="$(cd "$(dirname "$0")" && pwd)"
PYTHONPATH="$PWD" .venv/bin/python -B "$D/logprompt.py" "$T" "$OPEN_ROOT"
for tag in m u; do
 (cd "$T/$tag"
 if [ "$tag" = u ]; then defs=""; objs="../uf/LinearGguf.o"; else defs="-DWITH_MIXER=1"; objs="build/qtarget.o build/trial.o"; fi
 sed 's/const auto ids = chatPrompt(kQwenChat,count);/const auto \&ids = prompts.at(count==512 ? 0 : 1); if (ids.size()!=count) throw std::runtime_error("prompt size mismatch");/' build/pair.mm > build/logs.mm
 xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev -mmacosx-version-min=26.4 -fobjc-arc $defs build/logs.mm $objs build/engine/metal/MetalBackendInstrumented.o build/engine/model/RuntimeInstrumented.o build/engine/libsplash.a -framework Foundation -framework Metal -framework IOKit -framework IOSurface -framework AVFoundation -framework CoreMedia -framework CoreVideo -o "$T/$tag-logs"
 echo "$tag linked")
done
