set -eu
d=../$1
xcrun -sdk macosx metal -std=metal4.0 -O3 -Wall -Wextra -Werror -I"$d/runtime" -Iruntime -mmacosx-version-min=26.4 -c "$d"/runtime/metal/kernels/shared/sparse_attention.metal -o "$d/sparse_attention.air"
