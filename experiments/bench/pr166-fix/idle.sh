#!/bin/bash
set -e
# Allow a complete model load in the other benchmark to finish before starting a new one.
for i in {1..120}; do
  if ! pgrep -x decode-profile >/dev/null; then
    sleep 5
    if ! pgrep -x decode-profile >/dev/null; then exit 0; fi
  fi
  sleep 3
done
exit 1
