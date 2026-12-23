set -eu
for tag in m a u; do
 (cd "$T/$tag"
 python3 -B ../harness.py
 if [ "$tag" = u ]; then defs=""; objs="../uf/LinearGguf.o"; else defs="-DWITH_MIXER=1"; objs="build/qtarget.o build/trial.o"; fi
 xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev -mmacosx-version-min=26.4 -fobjc-arc $defs build/pair.mm $objs build/engine/metal/MetalBackendInstrumented.o build/engine/model/RuntimeInstrumented.o build/engine/libsplash.a -framework Foundation -framework Metal -framework IOKit -framework IOSurface -framework AVFoundation -framework CoreMedia -framework CoreVideo -o "$T/$tag-pair"
 echo "$tag linked") &
 pids="${pids:-} $!"
done
for i in $pids; do wait "$i"; done
