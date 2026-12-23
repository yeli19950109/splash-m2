set -eu
python3 ../bench.py
python3 ../interleave.py
d=../both
xcrun -sdk macosx clang++ -std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4 -fobjc-arc -Iruntime/metal -DSPLASH_BACKEND_INSTRUMENTATION=1 -c build/metal-probe.mm -o build/metal-probe.o
xcrun -sdk macosx clang++ -std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4 -c build/comparison.cpp -o build/comparison.o
xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev -mmacosx-version-min=26.4 -fobjc-arc build/paired.mm build/comparison.o build/metal-probe.o "$d"/RuntimeInstrumented.o "$d"/libsplash.a -framework Foundation -framework Metal -framework IOKit -framework IOSurface -framework AVFoundation -framework CoreMedia -framework CoreVideo -o "$d"/paired
