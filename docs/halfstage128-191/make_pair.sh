set -eu
python3 ../make_pair.py
xcrun -sdk macosx metal -std=metal4.0 -O3 -Wall -Wextra -Werror -I../kv-swap/runtime -Iruntime -mmacosx-version-min=26.4 -c build/pair.metal -o build/pair.air
xcrun -sdk macosx clang++ -std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4 -c build/pair.cpp -o build/pair.o
xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev -mmacosx-version-min=26.4 -fobjc-arc build/pair.mm build/pair.o build/engine/metal/MetalBackendInstrumented.o build/engine/model/RuntimeInstrumented.o build/engine/libsplash.a -framework Foundation -framework Metal -framework IOKit -framework IOSurface -framework AVFoundation -framework CoreMedia -framework CoreVideo -o build/pair
LC_ALL=C
xcrun -sdk macosx metallib build/metal/{decode,prefill,shared}/*.air build/pair.air -o build/pair.metallib
