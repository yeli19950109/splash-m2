set -eu
d=../$1
xcrun -sdk macosx metallib build/metal/prefill/{chunk_attention,sparse_chunk_attention}.air build/metal/shared/{attention_qkv,attention_splits,block_indexer,kv_path_commit,kv_stage,paged_attention,residency,rope,row_copy}.air "$d"/sparse_attention.air build/engine-tests/attention-store-test.air build/metal/decode/linear_gguf_sgmatrix.air -o "$d"/test.metallib
