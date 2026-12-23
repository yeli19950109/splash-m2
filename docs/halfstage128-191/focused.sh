set -eu
sed '$i\
  return 0;
' dev/tests/engine/paged_attention_plan_test.mm > build/focused-fixture.inc
xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev -Idev/tests/engine -Ibuild -mmacosx-version-min=26.4 -fobjc-arc ../focused.mm build/engine/libsplash.a -framework Foundation -framework Metal -framework IOKit -framework IOSurface -framework AVFoundation -framework CoreMedia -framework CoreVideo -o build/focused
for v in kv-swap k kv separate; do
  build/focused "../$v/test.metallib" > "../results/$v-focused.log" 2>&1 || { tail -10 "../results/$v-focused.log"; exit 1; }
  tail -1 "../results/$v-focused.log"
done
