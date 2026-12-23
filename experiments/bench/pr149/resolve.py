from pathlib import Path
import re,subprocess
def get(n,ver): return subprocess.check_output(['git','show',ver+':'+str(n)]).decode()
def resolve(n,fn):
 p=Path(n)
 i=iter(range(100))
 p.write_text(re.sub('<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> upstream/apple7-m1-1.8.1\n',lambda m:fn(next(i),*m.groups()),p.read_text(),flags=re.S))
def use(n,ver=':3'): Path(n).write_text(get(n,ver))
Path("README.md").write_text(get("README.md",":2").replace("version 1.8.0,", "version 1.8.1,"))
use('dev/tests/engine/kernel_selection_golden.txt')
use('runtime/metal/kernels/shared/hyper_connection.metal')
use('runtime/metal/kernels/shared/gguf_float.metal')
resolve('dev/tools/check_architecture.py',lambda i,a,b:b.replace('ENGINE_LINE_BUDGET = 36_657','# The M2 Max branch adds 60 lines for ANE mixer startup, idle release and restore.\nENGINE_LINE_BUDGET = 36_717'))
resolve('runtime/model/Runtime.cpp',lambda i,a,b:b.replace('*reads, layers);','*reads, layers, false);'))
resolve('runtime/ops/KernelCalibration.hpp',lambda i,a,b:a+'            kApple7Gdn, kHyperNorm,\n')
resolve('runtime/ops/MoE.hpp',lambda i,a,b:b+a)
resolve('runtime/ops/MoE.cpp',lambda i,a,b:a[:a.index('  graph.add')]+b[b.index('  graph.add'):])
n='runtime/metal/kernels/shared/block_indexer.metal'
resolve(n,lambda i,a,b:b)
p=Path(n)
s=p.read_text().replace('(Products) \\', '(Swizzle, Products) \\').replace('indexer_load_queries(tile,','indexer_load_queries<Swizzle>(tile,').replace('indexer_load_index(tile,','indexer_load_index<Swizzle>(tile,')
s=s.replace('reinterpret_cast<threadgroup uint4 *>(tile.k)[chunk] = data;', '''const uint dst = Swizzle ? (row * kScoreChunks + ((chunk % kScoreChunks) ^ (row & 7))) : chunk;                 \\
      reinterpret_cast<threadgroup uint4 *>(tile.k)[dst] = data;''')
s=re.sub(r'(INDEXER_SCORE(?:_TREE)?)\(indexer_tile_products(_sgf)?\(', lambda m:m[1]+'('+('true' if m[2] else 'false')+', indexer_tile_products'+(m[2] or '')+'(',s)
p.write_text(s)
n='runtime/metal/kernels/common/sparse_attention_sgf.h'
def sparse(i,a,b):
 if i==0: return a.replace('  alignas(16) Staged values[SPLASH_KV_HEAD_DIMENSION * kValStride];\n',b[b.index('  // NVFP4'):])
 if i==2: return a.replace('  {\n    device const ushort','  if constexpr (kStagedQueryBlocks > 0) {\n    device const ushort')+b
 if i==3: return a[:a.index('    if constexpr')]+b[:b.index('    } else {')]+'    } else '+a[a.index('if constexpr'):]
 if i==4: return b
 if i==7: return a[:a.index('        } else if')]+ '        } else '+b[b.index('if constexpr'):b.index('#pragma unroll')]+a[a.index('#pragma unroll'):].replace('    for (uint b = kStagedQueryBlocks; b < 4; ++b)\n      qk_block(b, [&](uint t) { return queries[b - kStagedQueryBlocks][t]; });','''    for (uint b = kStagedQueryBlocks; b < 4; ++b)
      qk_block(b, [&](uint t) {
        if constexpr (kStagedQueryBlocks > 0) return queries[b - kStagedQueryBlocks][t];
        const uint d = 64 * b + block_dimension(fm, t);
        return uint(q0[d]) | (uint(q1[d]) << 16);
      });''')
 if i==8: return a[:a.index('    threadgroup const')]+b[b.index('    if constexpr (Packed)'):b.index('    constexpr uint ValStride')]+a[a.index('    threadgroup const'):]
 return a
resolve(n,sparse)
p=Path(n)
s=p.read_text().replace('a lane reads int8 keys and their\n// scales from the cache itself.', 'INT8 stages keys and scales\n// alongside values.').replace('    constexpr uint ValStride = SparseScratch<CacheElement>::kValStride;\n','').replace('template <uint KVHeads>\ninline void sparse_gather_nvfp4_keys','template <uint KVHeads, uint Group>\ninline void sparse_gather_nvfp4_keys').replace('SparseScratch<SplashKvNvfp4>', 'SparseScratch<SplashKvNvfp4, Group>').replace('template <uint KVHeads, uint Chunks> struct SparseNvfp4Values','template <uint KVHeads, uint Chunks, uint Group> struct SparseNvfp4Values').replace('SparseNvfp4Values<KVHeads, ValueChunks>', 'SparseNvfp4Values<KVHeads, ValueChunks, G>').replace('      } else {\n        key_rows[s]', '      } else if constexpr (!Packed) {\n        key_rows[s]').replace('          if constexpr (Packed) key_block_scales[s] = tensors.key_scales + ulong(page_token_index) * Bytes::TokenScale;\n','')
p.write_text(s)
