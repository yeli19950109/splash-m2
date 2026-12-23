#!/bin/bash
set -e
root="$PWD/build/pr149"
for id in 353e4daf 0bf5035c 13124e0d abc56339; do
 dir=$root/$id
 if [ "$id" = 353e4daf ]; then
   mkdir -p "$dir"
   git archive "$id" | tar -xf - -C "$dir"
   git archive "$id":dev tests benchmarks | tar -xf - -C "$dir/dev"
 else
   cp -cpR "$root/353e4daf" "$dir"
   git diff --name-only 353e4daf "$id" -- runtime | while read f; do git show "$id:$f" > "$dir/$f"; done
 fi
 # A common ABI header would trigger every Metal TU. Only the expert and
 # column kernels include the affected functions. Build all TUs to keep the comparison exact.
 make -C "$dir" -j10 build/engine-tests/decode-profile build/splash.metallib > "$dir.log" 2>&1 || { tail -12 "$dir.log"; exit 1; }
 echo "built $id"
done
