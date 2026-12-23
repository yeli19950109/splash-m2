#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_mma_tile.h"

using namespace gguf_mma;

// A joint grid of the same-format segments in a gated attention input.
// Each weight plane starts at column zero. Output addresses retain the
// packed segment offsets, including when V uses a separate dispatch.
template <class F>
kernel void gguf_prefill_mma_qkv(device bfloat *input [[buffer(0)]],
                                 device uchar *qa [[buffer(1)]], device uchar *qb [[buffer(2)]],
                                 device uchar *qm [[buffer(3)]], device uchar *ka [[buffer(4)]],
                                 device uchar *kb [[buffer(5)]], device uchar *km [[buffer(6)]],
                                 device uchar *va [[buffer(7)]], device uchar *vb [[buffer(8)]],
                                 device uchar *vm [[buffer(9)]], device bfloat *output [[buffer(10)]],
                                 constant GgufPrefillSegmentsParams &p [[buffer(11)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[2 * kPrefillStage];
  threadgroup half2 tl[1];
  static_assert(F::Kind != QuantCodebook, "Q/K/V uses linear or integer weights");
  const uint column = group.y * GGUF_TILE_COLUMNS;
  const uint segment = column < p.cols[0] ? 0 : column < p.cols[0] + p.cols[1] ? 1 : 2;
  const uint origin = column - (segment == 0 ? 0 : segment == 1 ? p.cols[0] : p.cols[0] + p.cols[1]);
  device uchar *w0 = segment == 0 ? qa : segment == 1 ? ka : va;
  device uchar *w1 = segment == 0 ? qb : segment == 1 ? kb : vb;
  device uchar *meta = segment == 0 ? qm : segment == 1 ? km : vm;
  const uint first = group.x * kPrefillRows, stride = p.out_stride;
  device bfloat *out = output + ulong(first) * stride + p.offset[segment] + origin;
  prefill_tile<F>(input + ulong(first) * p.input_size, w0, w1, meta, p.input_size, origin, p.rows - first,
                  stage, tl, lane, sg,
                  [&](uint row, uint col, float v) { out[row * stride + col] = bfloat(v); });
}

using MmaQkvKernel = void(device bfloat *, device uchar *, device uchar *, device uchar *, device uchar *,
                          device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                          device bfloat *, constant GgufPrefillSegmentsParams &, uint2, uint, uint);
template [[host_name("gguf_prefill_mma_qkv_q4k")]] kernel MmaQkvKernel gguf_prefill_mma_qkv<FmtQ4K>;
template [[host_name("gguf_prefill_mma_qkv_q80")]] kernel MmaQkvKernel gguf_prefill_mma_qkv<FmtQ80>;
