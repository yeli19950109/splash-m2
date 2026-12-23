from pathlib import Path
import difflib
d=Path('../separate')
path=Path('runtime/metal/kernels/common/sparse_attention_sgf.h')
base=path.read_text()
s=base
def sub(a,b,n=1):
 global s
 assert s.count(a)==n,a
 s=s.replace(a,b)
sub('template <typename CacheElement> struct SparseScratch {','template <typename CacheElement, bool HalfKeys = false> struct SparseScratch {')
sub('kInt8Scales = kInt8Keys + 32 * kSparseInt8KeyStride;', '''kInt8Scales =
      kInt8Keys + 32 * (HalfKeys ? kSparseKeyStride * sizeof(half) : kSparseInt8KeyStride);''')
sub('template <uint KVHeads, typename CacheElement, uint Threads>\ninline void sparse_gather_values(threadgroup SparseScratch<CacheElement> &scratch,','''inline uint sparse_int8_key_row(uint token);

template <uint KVHeads, typename CacheElement, uint Threads, bool HalfKeys>
inline void sparse_gather_values(threadgroup SparseScratch<CacheElement, HalfKeys> &scratch,''')
sub('SparseScratch<CacheElement>::kInt8Scales','SparseScratch<CacheElement, HalfKeys>::kInt8Scales',3)
sub('''      for (uint h = 0; h < 2; ++h)
        *reinterpret_cast<threadgroup uint4 *>(scratch.values + SparseScratch<CacheElement>::kInt8Keys +
                                               (token + h) * kSparseInt8KeyStride + first) = key[i][h];''','''      for (uint h = 0; h < 2; ++h) {
        threadgroup int8_t *keys = scratch.values + SparseScratch<CacheElement>::kInt8Keys;
        if constexpr (HalfKeys) {
          // Stage the keys beside the values without a second gather or barrier.
          threadgroup uint4 *stage = reinterpret_cast<threadgroup uint4 *>(keys);
          const uint run = (sparse_int8_key_row(token + h) * kSparseKeyStride + first) / 8;
          uint words[8];
#pragma unroll
          for (uint j = 0; j < 4; ++j) {
            words[2 * j] = as_type<uint>(int8_pair(key[i][h][j]));
            words[2 * j + 1] = as_type<uint>(int8_pair(key[i][h][j] >> 8));
          }
          stage[run] = uint4(words[0], words[1], words[2], words[3]);
          stage[run + 1] = uint4(words[4], words[5], words[6], words[7]);
        } else {
          *reinterpret_cast<threadgroup uint4 *>(keys + (token + h) * kSparseInt8KeyStride + first) = key[i][h];
        }
      }''')
sub('uint Rows = SPLASH_ATTENTION_TILE_ROWS>', 'uint Rows = SPLASH_ATTENTION_TILE_ROWS, bool HalfKeys = false>')
sub('ulong slot, threadgroup SparseScratch<CacheElement> &scratch,','ulong slot, threadgroup SparseScratch<CacheElement, HalfKeys> &scratch,')
sub('conditional_t<Packed || HalfStage,', 'conditional_t<Packed || HalfStage || HalfKeys,')
sub('''        } else if constexpr (HalfStage) {
          threadgroup const uint4 *stage = reinterpret_cast<threadgroup const uint4 *>(scratch.values) +''','''        } else if constexpr (HalfStage || HalfKeys) {
          constexpr uint Offset = HalfKeys ? SparseScratch<CacheElement>::kInt8Keys : 0;
          threadgroup const uint4 *stage = reinterpret_cast<threadgroup const uint4 *>(scratch.values + Offset) +''')
patch=[]
def write(p,s):
 (d/p).parent.mkdir(parents=True,exist_ok=True)
 (d/p).write_text(s)
 patch.extend(difflib.unified_diff(p.read_text().splitlines(True),s.splitlines(True),'a/'+str(p),'b/'+str(p)))
write(path,s)
p=Path('runtime/metal/kernels/shared/sparse_attention.metal')
s=p.read_text()
sub('q8sgf::SparseScratch<CacheElement> scratch;', 'q8sgf::SparseScratch<CacheElement, Group == 8 && is_same<CacheElement, int8_t>::value> scratch;')
write(p,s)
(d/'variant.patch').write_text(''.join(patch))
