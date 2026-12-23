#!/bin/bash
set -e
cd "$(dirname "$0")/candidate"
make -o build/splash.metallib -j8 build/engine-tests/decode-profile > ../build.log 2>&1 || { tail -15 ../build.log; exit 1; }
cp -p build/engine-tests/decode-profile ../D/
