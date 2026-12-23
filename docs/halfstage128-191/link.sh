set -eu
d=../$1
mkdir -p "$d"
if [ "$1" = base ]; then cp build/metal/shared/sparse_attention.air "$d/"; fi
xcrun -sdk macosx metallib build/metal/prefill/{chunk_attention,sparse_chunk_attention}.air build/metal/shared/{attention_qkv,attention_splits,block_indexer,kv_path_commit,kv_stage,paged_attention,residency,rope,row_copy}.air "$d"/sparse_attention.air -o "$d"/sweep.metallib
