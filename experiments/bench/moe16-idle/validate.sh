#!/bin/bash
set -e
d=build/moe16-idle
b=build/engine-tests
make -j8 "$b"/{decode-profile,kernel-selection,execution-plans,model-execution-plans,operator-workspace,gguf-moe} build/splash > "$d/rebuild.log" 2>&1 || { tail -12 "$d/rebuild.log"; exit 1; }
for t in execution-plans model-execution-plans operator-workspace; do
    "$b/$t" > "$d/$t.log" 2>&1 || { tail -10 "$d/$t.log"; exit 1; }
    tail -1 "$d/$t.log"
done
"$b/kernel-selection" --library build/splash.metallib dev/tests/engine/kernel_selection_golden.txt > "$d/selection.log" 2>&1 || { tail -20 "$d/selection.log"; exit 1; }
grep -E 'pipelines that|groups of|9 to 16' "$d/selection.log"
SPLASH_TEST_FORMATS=q4k,q6k,q20,iq4xs,nvfp4 "$b/gguf-moe" "$b/production-and-test.metallib" > "$d/moe.log" 2>&1 || { tail -12 "$d/moe.log"; exit 1; }
tail -1 "$d/moe.log"
