set -e
for tag in m a; do
 (cd "$T/$tag"
 python3 -B "$T/inject.py"
 flags="-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -Iruntime/ops -mmacosx-version-min=26.4"
 xcrun -sdk macosx clang++ $flags -c build/trial.cpp -o build/trial.o &
 pid=$!
 xcrun -sdk macosx clang++ $flags -c runtime/model/QwenTarget.cpp -o build/qtarget.o
 wait "$pid"
 echo "$tag done")
done
