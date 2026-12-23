#!/bin/bash
set -euo pipefail
: "${T:?Set the existing test path}"
# Use the same SDK as metal.sh. Only the Xcode tool lookup changes.
sed 's/\["xcrun", "-sdk", "macosx", "metal-opt"/["xcrun", "--no-cache", "-sdk", "macosx", "metal-opt"/' dev/tools/check_kernel_memory.py > "$T/check_kernel_memory.py"
airs=()
for f in build/metal/{decode,prefill,shared}/*.air; do
 if [[ "$f" == build/metal/shared/gguf_linear_mma.air ]]; then airs+=("$T/q.air"); else airs+=("$f"); fi
done
.venv/bin/python -B "$T/check_kernel_memory.py" "${airs[@]}" "$T/uf/extra.air" | tee "$T/memory.log"
