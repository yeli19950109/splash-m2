#!/bin/bash
set -e
d="$PWD/build/m2max-166"
for n in {1..160}; do
  if grep -q 'fused census' "$d/runs/rows16-before-2.log" 2>/dev/null; then break; fi
  sleep 4
done
grep -q 'fused census' "$d/runs/rows16-before-2.log"
bash "$d/traces.sh" > "$d/trace-result.log" 2>&1
tail -12 "$d/trace-result.log"
for v in old-1 new-1 new-2 old-2; do
 for k in {1..100}; do
    if ! pgrep -x 'decode-profile|trace-base|trace-fixed' >/dev/null; then break; fi
    sleep 3
 done
 if pgrep -x 'decode-profile|trace-base|trace-fixed' >/dev/null; then exit 1; fi
 python3 -B -u "$d/service.py" "$v" >> "$d/service.log" 2>&1 || { tail -16 "$d/service.log"; exit 1; }
done
tail -7 "$d/service.log"
