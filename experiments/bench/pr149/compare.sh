#!/bin/bash
set -e
out=build/pr149
for i in {1..180}; do
  if ! pgrep -x gguf-moe >/dev/null && grep -q "is up to date" "$out/abc56339.log" 2>/dev/null; then break; fi
  sleep 2
done
grep -q 'is up to date' "$out/abc56339.log"
for t in plain draft; do
  bash "$out/replay.sh" "$t-353e4daf-1" "$t-0bf5035c-1" "$t-13124e0d-1" "$t-abc56339-1" "$t-abc56339-2" "$t-13124e0d-2" "$t-0bf5035c-2" "$t-353e4daf-2"
done
bash "$out/replay.sh" plain-base-11 plain-split-5 plain-finalmoe-1 plain-finalmoe-2 plain-split-6 plain-base-12
bash "$out/replay.sh" rows16-base-1 rows16-moe-1 rows16-moe-2 rows16-base-2
