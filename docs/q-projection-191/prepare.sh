#!/bin/bash
# Invoke from the Splash repo containing the two pinned revisions.
set -euo pipefail
: "${T:?Set T to an empty, absolute scratch directory}"
D="$(cd "$(dirname "$0")" && pwd)"
export T
test -d "$T"
case "$T" in /*) ;; *) exit 2;; esac
for item in m:bc2cf78357f1a2774965628d5ca6283fc79a82cf u:8f16763dc3132197ef78996775fc096e8059a009 a:8f16763dc3132197ef78996775fc096e8059a009; do
    dir="$T/${item%:*}"
    mkdir "$dir"
    GIT_INDEX_FILE="$dir-tmpindex" git -c core.fsmonitor=false read-tree "${item#*:}"
    GIT_INDEX_FILE="$dir-tmpindex" git -c core.fsmonitor=false checkout-index --all --prefix="$dir/"
    git -c core.fsmonitor=false -C "$dir" init -q
done
git -c core.fsmonitor=false -C "$T/m" apply "$D/m2max-q.patch"
git -c core.fsmonitor=false -C "$T/a" apply "$D/upstream-gates-benchmark.patch"
git -c core.fsmonitor=false -C "$T/a" apply "$D/m2max-q.patch"
git -c core.fsmonitor=false -C "$T/u" apply "$D/upstream-qkv.patch"
