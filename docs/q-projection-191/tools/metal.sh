set -euo pipefail
export LC_ALL=C
compile() {
  xcrun --no-cache -sdk macosx metal -std=metal4.0 -O3 -Wall -Wextra -Werror -I"$T/$1/runtime" -mmacosx-version-min=26.4 -c "$T/$1/runtime/metal/kernels/$2.metal" -o "$T/$3.air"
}
link_shader() {
  local tag=$1 libs=()
  for f in build/metal/{decode,prefill,shared}/*.air; do
    case "$tag:$f" in
    m:*gguf_linear_mma.air|a:*gguf_linear_mma.air) libs+=("$T/q.air");;
    a:*moe_gguf_mma.air|u:*moe_gguf_mma.air) libs+=("$T/moe.air");;
    u:*ane_ffn.air) libs+=("$T/ane.air");;
    *) libs+=("$f");;
    esac
  done
  if [ "$tag" = u ]; then libs+=("$T/uf/extra.air"); fi
  xcrun --no-cache -sdk macosx metallib "${libs[@]}" -o "$T/$tag.metallib"
  echo "$tag done"
}
if [ "$1" = start ]; then
 compile m shared/gguf_linear_mma q & qid=$!
 compile u shared/moe_gguf_mma moe & mid=$!
 compile u prefill/ane_ffn ane & aid=$!
 wait $qid; wait $mid; wait $aid
 link_shader m & lid=$!
 link_shader a
 wait $lid
else
 link_shader u
fi
