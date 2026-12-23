// GGUF quantized GEMMs for Apple7/8 (M1/M2) on simdgroup MMAs (kernels/common/gguf_mma_tile.h): the bindings,
// grids and outputs of the staged kernels of gguf_linear.metal, which run MPP matmul2d there. Decode tiles hold 8, 16
// or 32 rows (and 24, for prefill chunks of 17 to 24 rows) in two simdgroups of 32 columns, each over its own stage;
// prefill chunks of more than 32 rows run 64-row tiles of four simdgroups over a shared stage.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_mma_tile.h"

using namespace gguf_mma;

// The prefill kernels: grid (64-row tiles of the chunk, column tiles of the segment), four simdgroups; the residual
// and gate kernels read aux at buffer 5, the plain one binds none (as gguf_prefill_*). An element's offset is 32-bit
// from the tile's first (its row is below 64): with a 64-bit address each, the 32 elements a lane stores set the
// kernels' registers (89, against 79-85 in their K loops), and the 2048-row chunks of Q6_K 8192 x 256, whose K is 8
// steps, ran 2.7% slower on an M1 Pro.
template <class F, GgufEpilogue Ep, class Out = bfloat>
inline void gguf_prefill_mma(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                             device Out *output, device bfloat *aux, constant GgufPrefillMmaParams &p, uint2 group,
                             uint simd_lane, uint simd_group, threadgroup half *stage, threadgroup half2 *tl) {
  quant_pair_table<F>(tl, simd_group * 32 + simd_lane, kPrefillThreads);
  const uint stride = p.out_stride;
  const uint first = group.x * kPrefillRows, rows = p.rows > first ? p.rows - first : 0;
  const uint origin = group.y * GGUF_TILE_COLUMNS;
  const ulong tile = ulong(first) * stride + p.out_offset + origin;
  device Out *out = output + tile;
  device bfloat *in = Ep == EpNone ? aux : aux + tile;
  prefill_tile<F>(input + ulong(first) * p.input_size, w0, w1, meta, p.input_size, origin, rows, stage, tl, simd_lane,
                  simd_group, [&](uint row, uint column, float v) {
                    const uint o = row * stride + column;
                    out[o] = gguf_epilogue<Ep, Out>(v, in, o);
                  });
}
#define GGUF_PREFILL_MMA_BUFFERS(Out)                                                                              \
  device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],             \
      device uchar *meta [[buffer(3)]], device Out *output [[buffer(4)]]
#define GGUF_PREFILL_MMA_THREAD                                                                                    \
  uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],                      \
      uint simd_group [[simdgroup_index_in_threadgroup]]
#define GGUF_PREFILL_MMA_TABLES(F)                                                                                 \
  threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];                                     \
  threadgroup half stage[2 * kPrefillStage]
#define GGUF_PREFILL_MMA(F, f, suffix, Out)                                                                        \
  kernel void gguf_prefill_mma_##f##_##suffix(GGUF_PREFILL_MMA_BUFFERS(Out),                                       \
                                              constant GgufPrefillMmaParams &p [[buffer(5)]],                         \
                                              GGUF_PREFILL_MMA_THREAD) {                                           \
    GGUF_PREFILL_MMA_TABLES(F);                                                                                    \
    gguf_prefill_mma<F, EpNone, Out>(input, w0, w1, meta, output, nullptr, p, group, simd_lane, simd_group, stage, \
                                     tl);                                                                          \
  }
GGUF_PREFILL_MMA(FmtQ4K, q4k, a, bfloat)
GGUF_PREFILL_MMA(FmtQ80, q80, a, bfloat)

#define TRIAL_PREFILL_MMA(F, f, suffix, Out)                                                                        \
  kernel void trial_prefill_mma_##f##_##suffix(GGUF_PREFILL_MMA_BUFFERS(Out),                                       \
                                              constant GgufPrefillMmaParams &p [[buffer(5)]],                         \
                                              GGUF_PREFILL_MMA_THREAD) {                                           \
    GGUF_PREFILL_MMA_TABLES(F);                                                                                    \
    gguf_prefill_mma<F, EpNone, Out>(input, w0, w1, meta, output, nullptr, p, uint2(group.x,group.y+(group.y/4u)*4u), simd_lane, simd_group, stage, \
                                     tl);                                                                          \
  }
TRIAL_PREFILL_MMA(FmtQ4K, q4k, a, bfloat)
TRIAL_PREFILL_MMA(FmtQ80, q80, a, bfloat)
