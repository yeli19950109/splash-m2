#!/bin/bash
# Run from the archive checkout. All builds and captures stay in a new temporary directory.
set -eu
unset STAGED
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
work=$(mktemp -d "${TMPDIR:-/tmp}/splash-lastrow.XXXXXXXX")
echo "Experiment files in $work"
cp "$here"/*.{py,sh,patch} "$work/"
cd "$work"
source ./models.sh
git clone --local --no-checkout "$repo" src
git -C src checkout --detach 8f16763dc3132197ef78996775fc096e8059a009
python3 inputs.py
for variant in base hc both; do
  case "$variant" in
    hc) git -C src checkout --detach 2fa8df491a4652a6a7241bf83bcc49beb8bf586f ;;
    both) git -C src checkout --detach 51b6701ec8a9cdaa3928fe005cb9c64e559437ae ;;
  esac
  mkdir "$variant"
  (
    cd src
    make -j8 build/splash build/engine-tests/teacher-logits build/engine-tests/decode-profile
    cp build/*.metallib build/engine/libsplash.a build/engine/model/RuntimeInstrumented.o "../$variant/"
    bash ../probe-build.sh "$variant"
  )
done
(cd src && bash ../interleave.sh)
for variant in base hc both; do
  bash numeric.sh "$variant" SC 1 '1 17 24 33 128 511 512 2047 2048 2049 2052 2177 4096 4233 8192 16384'
  bash numeric.sh "$variant" OU 2 '24 128 512 2048 2052 2177 4096 4233 8192'
done
python3 compare-probe.py base hc both > parity.csv
bash speed.sh SC OU
