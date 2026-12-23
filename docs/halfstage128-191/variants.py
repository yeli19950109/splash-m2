from pathlib import Path
import difflib
path=Path("runtime/metal/kernels/common/sparse_attention_sgf.h")
base=path.read_text()
def variant(name, half_v, shuffle=False):
    s=base
    def sub(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    sub("Each of the tile's G simdgroups owns", "Each simdgroup in a part owns")
    sub('G8\'s INT8 keys and values are converted to exact half once a step, into the','G8\'s INT8 keys are converted to exact half once a step, into the')
    sub('A thread takes 16 dimensions of two tokens of a\n// slot, adjacent ones of the keys and then one PV step\'s of the values, and','A thread takes 16 dimensions of four tokens in a\n// part of four rows, or two tokens in a whole tile. The first warp handles scales,\n// with')
    sub('The first warp handles scales,\n// with\n// the first 32 threads a token\'s scales;', "The first 32 threads\n// take a token's scales each;")
    sub('template <uint KVHeads>\ninline void sparse_gather_int8_keys', 'template <uint KVHeads, uint Tokens>\ninline void sparse_gather_int8_keys')
    sub('  const uint token = 2 * (thread_index / 16), first = thread_index % 16 * 16;', '''  static_assert(Tokens == 2 || Tokens == 4, "a thread takes a pair or a whole slot");
  const uint token = Tokens * (thread_index / 16), first = thread_index % 16 * 16;''')
    sub('  uint4 key[2] = {uint4(0), uint4(0)};', '  uint4 key[Tokens] = {};')
    a=s.index('inline void sparse_gather_int8_keys')
    b=s.index('// The first of the two value tokens',a)
    tmp=s[a:b].replace('h < 2;', 'h < Tokens;')
    if shuffle:
        tmp=tmp.replace('  uint4 key[Tokens]', '  const uint swap = Tokens == 4 ? ((slot & 1) << 1) : 0;\n  uint4 key[Tokens]').replace('page_token + h','page_token + (h ^ swap)').replace('sparse_int8_key_row(token + h)','sparse_int8_key_row(token + (h ^ swap))')
    s=s[:a]+tmp+s[b:]
    sub('inline void sparse_load_int8_values(', 'template <uint Tokens>\ninline void sparse_load_int8_values(')
    sub('thread uint4 (&data)[2]) {\n  const uint token = sparse_int8_value_token(thread_index), first = thread_index % 16 * 16;\n  data[0] = 0;\n  data[1] = 0;', '''thread uint4 (&data)[Tokens]) {
  const uint token = Tokens == 4 ? 4 * (thread_index / 16) : sparse_int8_value_token(thread_index);
  const uint first = thread_index % 16 * 16;
#pragma unroll
  for (uint h = 0; h < Tokens; ++h) data[h] = 0;''')
    sub('''    for (uint h = 0; h < 2; ++h)
      data[h] = *reinterpret_cast<device const uint4 *>(values + 2 * h * SPLASH_KV_HEAD_DIMENSION);''','''    for (uint h = 0; h < Tokens; ++h)
      data[h] = *reinterpret_cast<device const uint4 *>(values + (4 / Tokens) * h * SPLASH_KV_HEAD_DIMENSION);''')
    sub('''inline void sparse_store_int8_values(threadgroup SparseScratch<int8_t> &scratch, uint thread_index,
                                     thread const uint4 (&data)[2]) {
  const uint token = sparse_int8_value_token(thread_index), first = thread_index % 16 * 16;''','''inline void sparse_store_int8_pair(threadgroup SparseScratch<int8_t> &scratch, uint token, uint first,
                                   uint4 even, uint4 odd) {''')
    sub('int8_pair(data[0][i] >> (8 * j)), high = int8_pair(data[1][i] >> (8 * j))','int8_pair(even[i] >> (8 * j)), high = int8_pair(odd[i] >> (8 * j))')
    sub("""  // G8's INT8 stages its keys, then after QK its values, as exact half, when
  // its 256 threads take the 16 x 16 pairs of tokens and chunks (a whole tile).
  constexpr bool HalfStage = StagedKeys && G == 8 && Threads == 256;""","""  // A step has 32 tokens with 16 chunks each. With four rows, the
  // 128 threads each gather one chunk of all four tokens of one slot.
  constexpr bool HalfStage = StagedKeys && G == 8 && (Threads == 128 || Threads == 256);
  constexpr uint Tokens = Threads == 128 ? 4 : 2;
  static_assert(!HalfStage || Threads * Tokens == 32 * 16, "cover the step exactly");""")
    sub('sparse_gather_int8_keys<KVHeads>(', 'sparse_gather_int8_keys<KVHeads, Tokens>(')
    sub('uint4 value_chunks[2];','uint4 value_chunks[Tokens];')
    sub('sparse_load_int8_values(scratch,','sparse_load_int8_values<Tokens>(scratch,')
    storeV="""        // PV consumes tokens 0 and 2 together, then 1 and 3.
        sparse_store_int8_pair(scratch, token, first, value_chunks[0], value_chunks[2]);
        sparse_store_int8_pair(scratch, token + 1, first, value_chunks[1], value_chunks[3]);""" if half_v else """        // One word holds a dimension's four contiguous INT8 values.
        threadgroup uint *stage = reinterpret_cast<threadgroup uint *>(scratch.values);
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
#pragma unroll
          for (uint j = 0; j < 4; ++j) {
            const uint4 bytes(value_chunks[0][i], value_chunks[1][i], value_chunks[2][i], value_chunks[3][i]);
            stage[sparse_value_index<int8_t>(first + 4 * i + j, token) / 4] =
                as_type<uint>(uchar4(bytes >> (8 * j)));
          }
        }"""
    sub('      sparse_store_int8_values(scratch, thread_index, value_chunks);', """      const uint first = thread_index % 16 * 16;
      if constexpr (Tokens == 4) {
        const uint token = 4 * (thread_index / 16);
"""+storeV+"""
      } else {
        sparse_store_int8_pair(scratch, sparse_int8_value_token(thread_index), first, value_chunks[0], value_chunks[1]);
      }""")
    if not half_v:
        sub("if constexpr (HalfStage) {\n      // G8's INT8 takes","if constexpr (HalfStage && Tokens == 2) {\n      // G8's INT8 takes")
        sub("G8's are exact half instead, over both the values' region","G8 stages keys as half over both the values' region")
    folder=Path('..')/name
    (folder/path).parent.mkdir(parents=True,exist_ok=True)
    (folder/path).write_text(s)
    (folder/'variant.patch').write_text(''.join(difflib.unified_diff(base.splitlines(True),s.splitlines(True),'a/'+str(path),'b/'+str(path))))
variant('k',False)
variant('kv',True)
variant('kv-swap',True,True)
