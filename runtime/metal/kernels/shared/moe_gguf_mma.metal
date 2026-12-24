// GGUF MoE experts for Apple7/8 (M1/M2) on the simdgroup MMA tile (kernels/common/gguf_mma_tile.h): the bindings,
// grids and outputs of moe_expert_gguf_m<rows>_gate_up[_mixed] and _down (kernels/shared/moe_gguf.metal), whose MPP
// matmul2d runs far below the MMA rate there. A tile runs the 8-, 16-, 24- or 32-row MMAs that hold its live rows, over the
// tiles of its pass's range (MOE_TILES_*, metal/abi/MoE.h).
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_mma_tile.h"
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/softcapped_swiglu.h"

using namespace gguf_mma;

namespace gguf_mma {
struct RoutedInputPair {
  device const bfloat *first;
  device const bfloat *second;
};

template <uint FM>
inline void load_inputs(RoutedInputPair pair, uint, uint k0, sgmatrix::Lane lane, thread uint2 (&v)[FM][2]) {
  static_assert(FM == 1, "the routed pair serves one row fragment");
  const uint column = k0 + 4 * (lane.fm >> 1) + 16 * (lane.fm & 1);
  v[0][0] = *reinterpret_cast<device const uint2 *>(pair.first + column);
  v[0][1] = *reinterpret_cast<device const uint2 *>(pair.second + column);
}
}

template <uint Routes>
inline auto moe_mma_inputs(device bfloat *input, device const uchar *routes, MoeTileDescriptor tile,
                           uint width, sgmatrix::Lane lane) {
  if constexpr (Routes) {
    device const uint *grouped = reinterpret_cast<device const uint *>(routes) + tile.first_row;
    const uint last = tile.rows - 1;
    return RoutedInputPair{input + ulong(grouped[min(uint(lane.fn), last)] / Routes) * width,
                           input + ulong(grouped[min(uint(lane.fn) + 1, last)] / Routes) * width};
  } else {
    return input + ulong(tile.first_row) * width;
  }
}

// A pass decodes its tensors' formats alone, as moe_gguf.metal's do: function constants 0 and 1 for the down pass
// (routed, shared) and 0-3 for the gate/up pass (ops/MoE.cpp passFormats: each once in ascending order, the last
// repeated past them). With every format's loops a pipeline holds each format's MMA walk for each live-row height,
// which the Metal compiler takes minutes to build on an M1 or M2, on the thread that first dispatches it.
constant uint kMmaMoeFormat0 [[function_constant(0)]];
constant uint kMmaMoeFormat1 [[function_constant(1)]];
constant uint kMmaMoeFormat2 [[function_constant(2)]];
constant uint kMmaMoeFormat3 [[function_constant(3)]];

// Tiles of at most GGUF_COLUMN_ROWS live rows may take the column tile, which rounds differently from the MMA. A
// build of this file for the tests alone (SPLASH_MMA_STAGED_TILES, dev/native.mk: TEST_STAGED_EXPERTS_LIB) declares
// moe_gguf.metal's function constant 6, with which the instrumented backend (BackendInstrumentation::stageExpertTiles)
// runs every tile on the MMA of its live rows, so that a row's bits do not depend on the rows that share its tile. The
// shipped library does not hold it here: the linker would then reorder the declarations of moe_gguf.metal's kernels.
#ifdef SPLASH_MMA_STAGED_TILES
constant bool kMoeStagedOnly [[function_constant(MOE_CONSTANT_STAGED_ONLY)]];
constant bool kMmaMoeColumnTiles = !is_function_constant_defined(kMoeStagedOnly) || !kMoeStagedOnly;
#else
constant constexpr bool kMmaMoeColumnTiles = true;
#endif

template <uint Count> struct moe_mma_formats {
  template <class Body> void operator()(uint format, Body body) const {
    if constexpr (Count > 3)
      if (kMmaMoeFormat3 != kMmaMoeFormat2 && format == kMmaMoeFormat3) return quant_format_switch(kMmaMoeFormat3, body);
    if constexpr (Count > 2)
      if (kMmaMoeFormat2 != kMmaMoeFormat1 && format == kMmaMoeFormat2) return quant_format_switch(kMmaMoeFormat2, body);
    if (kMmaMoeFormat1 != kMmaMoeFormat0 && format == kMmaMoeFormat1) return quant_format_switch(kMmaMoeFormat1, body);
    quant_format_switch(kMmaMoeFormat0, body);
  }
};

// Writes value(v, row, column) for the elements of `acc` in the tile's `live` rows to `out`, rows `stride` apart; row and
// column are the element's less the lane's own (l.fn, l.fm). A tile's grouped rows start at its first_row and the next
// tile's follow its live rows (moe_expert_slab.h), so a partial tile's padding rows are the next tile's. One pointer a
// lane and 32-bit offsets that every lane shares: with a 64-bit address an element beside the 32 live sums, the store
// and not the K loop set the 32-row down pass's registers, and an M1 Pro's core held 7 of its threadgroups, not 10.
template <uint FM, class Value>
inline void moe_mma_store(thread float2 (&acc)[FN][FM], sgmatrix::Lane l, uint live, device bfloat *out, uint stride,
                          Value value) {
  device bfloat *first = out + (l.fn * stride + l.fm);
#pragma unroll
  for (uint r = 0; r < FM; ++r)
#pragma unroll
    for (uint e = 0; e < 2; ++e)
      if (8 * r + e + l.fn < live)
#pragma unroll
        for (uint i = 0; i < FN; ++i)
          first[(8 * r + e) * stride + 8 * i] = value(acc[i][r][e], 8 * r + e, 8 * i);
}

// The grid formats on the column tile in a pass of Rows-row tiles (moe_mma_column_format but Q2_0, which the passes
// run on their own paths). Their path is in the 8-row passes alone: in the 32-row pass it gained 6-12% on Flash-Next's
// 64- and 128-row prefill chunks but cost its 2048-row chunk 0.6% with IQ2_XXS experts (M2 Max).
template <ushort Rows> constexpr bool moe_mma_grid_column_format(uint format) {
  return format != FmtQ20::Id && moe_mma_column_format(format, Rows);
}
// Whether one of a pass's formats (function constants 0 to Count - 1) is such a grid format: a constant of the
// pipeline, so a pass of none holds none of their column path, and Q2_0's pipelines stay as they were.
template <ushort Rows, uint Count> inline bool moe_mma_grid_column_pass() {
  bool any = moe_mma_grid_column_format<Rows>(kMmaMoeFormat0) || moe_mma_grid_column_format<Rows>(kMmaMoeFormat1);
  if constexpr (Count > 2)
    any = any || moe_mma_grid_column_format<Rows>(kMmaMoeFormat2) || moe_mma_grid_column_format<Rows>(kMmaMoeFormat3);
  return any;
}
// Whether one of a pass's formats is Q2_0. A pass of none leaves its column path out, whose registers would bound the
// threads of every other tile.
template <uint Count> inline bool moe_mma_q20_pass() {
  bool any = kMmaMoeFormat0 == FmtQ20::Id || kMmaMoeFormat1 == FmtQ20::Id;
  if constexpr (Count > 2) any = any || kMmaMoeFormat2 == FmtQ20::Id || kMmaMoeFormat3 == FmtQ20::Id;
  return any;
}
// Runs body(f) for `format` when it is such a grid format.
template <ushort Rows, uint Count, class Body> inline void moe_mma_grid_column(uint format, Body body) {
  moe_mma_formats<Count>()(format, [&](auto f) {
    if constexpr (moe_mma_grid_column_format<Rows>(decltype(f)::Id)) body(f);
  });
}

// The column tile of the grid formats (column_dot_rows_independent, Fp4Raw) with each group's values from mma_chunks:
// a codebook's pair-table entries and, with Codes (after mma_pair_table<F, true>), a nibble-code format's codes found
// by byte offsets two to a word, with Q4_K's header repacked (mma_meta). The same values in the same chains as
// gguf_column_tile.h's, where the one-row loops spent 40 instructions a group on IQ4_XS's 16 table addresses and 76
// on Q4_K's nibbles and halves. Other formats, whose decode mma_chunks does not change, run gguf_column_tile.h's.
template <class F, bool Codes>
constant constexpr bool kMmaColumnChunks =
    !kFp4Raw<F, true> && (F::Kind == QuantCodebook || (Codes && kNibbleCodes<F>));
template <class F, ushort Rows, bool Codes, class RowAt>
inline void moe_mma_column_rows(RowAt row_at, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                                device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                                thread float (&sums)[Rows]) {
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = 0.0f;
  // Groups and units by 32-bit offsets from the column's first (plane_group), where a 64-bit multiply-add a group
  // formed each address.
  const auto header = [&](uint u) { return mma_meta<F, Codes>(F::loadMeta(plane_group(tmeta, u, F::MetaBytes))); };
  typename F::Payload w = F::load(plane_group(tw0, g_begin, F::P0), plane_group(tw1, g_begin, F::P1));
  MmaMeta<F, Codes> m = header(g_begin / F::MetaGroups);
  for (uint g = g_begin; g < g_end; ++g) {
    // A header for several groups loads at its unit's first, where the last unit's is dead: loaded with the next
    // payload, it took the place of the one the group's coefficients still read, and the one-row Q4_K loop held both
    // (8 registers, 12 movs a group).
    if constexpr (F::MetaGroups > 1)
      if (g % F::MetaGroups == 0 && g != g_begin) m = header(g / F::MetaGroups);
    half4 v[8];  // v[i]: elements 4i..4i+3 of the group
    mma_chunks<F, Codes>(w, m, ushort(g % F::MetaGroups), tl,
                         [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                           v[c] = lo;
                           v[4 + c] = hi;
                         });
    if (g + 1 < g_end) {
      w = F::load(plane_group(tw0, g + 1, F::P0), plane_group(tw1, g + 1, F::P1));
      if constexpr (F::MetaGroups == 1) m = header(g + 1);
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      device const uint4 *xr = reinterpret_cast<device const uint4 *>(row_at(r) + g * 32);
      float sum = 0.0f;
#pragma unroll
      for (ushort i = 0; i < 8; ++i) {
        const uint4 q = xr[i / 2];
        const float4 xv = float4(as_type<bfloat4>(i % 2 ? q.zw : q.xy)), wv = float4(v[i]);
        sum = sum + wv.x * xv.x;
        sum = sum + wv.y * xv.y;
        sum = sum + wv.z * xv.z;
        sum = sum + wv.w * xv.w;
      }
      sums[r] += sum;
    }
  }
}
template <class F, ushort Rows, bool Codes, class RowInput>
inline void moe_mma_column(RowInput row_input, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                           device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                           thread float (&sums)[Rows]) {
  if constexpr (!kMmaColumnChunks<F, Codes>) {
    column_dot_rows_independent<F, Rows, true>(row_input, rows, input_size, w0, w1, meta, column, g_begin, g_end, tl,
                                               sums);
  } else if (Rows >= 2 && rows >= 2) {
    moe_mma_column_rows<F, Rows, Codes>(row_input, rows, input_size, w0, w1, meta, column, g_begin, g_end, tl, sums);
  } else {
    for (ushort r = 0; r < Rows; ++r) {
      float one[1] = {0.0f};
      if (r < rows) {
        const auto x = row_input(r);
        moe_mma_column_rows<F, 1, Codes>([&](uint) { return x; }, 1, input_size, w0, w1, meta, column, g_begin, g_end,
                                         tl, one);
      }
      sums[r] = one[0];
    }
  }
}

// Whether a pass's formats (function constants 0 to Count - 1) are all a split format (moe_mma_split_format): its
// grid holds MOE_MMA_SPLIT times its column tiles.
template <ushort Rows, uint Count> inline bool moe_mma_split_pass() {
  bool all = moe_mma_split_format(kMmaMoeFormat0, Rows) && moe_mma_split_format(kMmaMoeFormat1, Rows);
  if constexpr (Count > 2)
    all = all && moe_mma_split_format(kMmaMoeFormat2, Rows) && moe_mma_split_format(kMmaMoeFormat3, Rows);
  return all;
}
// A split pass's column tile: lane l sums column `column + l % W` (W = 32 / MOE_MMA_SPLIT) over part l / W of K's
// groups, and the lanes add the other parts' down to the first W, which hold the W columns' sums.
constant constexpr uint kSplitWidth = 32 / MOE_MMA_SPLIT;
template <ushort Rows, uint Count, class RowInput>
inline void moe_mma_split_column(uint format, RowInput row_input, uint rows, uint K, MoeGgufSegment s, uint column,
                                 uint lane, threadgroup half2 *table, thread float (&sums)[GGUF_COLUMN_ROWS]) {
  const uint groups = K / 32, which = lane / kSplitWidth;
  moe_mma_grid_column<Rows, Count>(format, [&](auto f) {
    column_dot_rows_independent<decltype(f), GGUF_COLUMN_ROWS, true>(row_input, rows, K, s.w0, s.w1, s.meta,
                                                        column + lane % kSplitWidth, which * groups / MOE_MMA_SPLIT,
                                                        (which + 1) * groups / MOE_MMA_SPLIT, table, sums);
  });
  for (uint r = 0; r < GGUF_COLUMN_ROWS; ++r)
    for (uint width = 16; width >= kSplitWidth; width /= 2) sums[r] += simd_shuffle_down(sums[r], width);
}

template <class F, bool Codes>
inline bool moe_mma_pair_entries(threadgroup half2 *tl, uint thread_index, uint threads) {
  if constexpr (Codes && kNibbleCodes<F>) {
    for (uint i = thread_index; i < kQuantPairTableEntries; i += threads)
      tl[i] = half2(half(int(i & 15) - int(F::Zero)), half(int(i >> 4) - int(F::Zero)));
    return true;
  } else {
    return quant_pair_entries<F>(tl, thread_index, threads);
  }
}

template <class F, bool Codes, uint Stride = kStride, class Meta>
inline void moe_stage_group(typename F::Payload w, Meta meta, ushort j, threadgroup half2 *tl,
                            threadgroup half *dst) {
  mma_chunks<F, Codes>(w, meta, j, tl, [&](ushort c, half4 lo, half4 hi) {
#pragma unroll
    for (ushort t = 0; t < 4; ++t) *reinterpret_cast<threadgroup half2 *>(dst + 8 * t + 2 * c) = half2(lo[t], hi[t]);
  });
}

// One simdgroup's 32 columns from `origin` over rows [0, 8 FM) of x, with optional MmaK4Meta repacking once per
// 8-step unit on 8-row (FM == 1) passes where accumulator registers leave ample headroom below 80 registers.
template <class F, uint FM, bool Early, bool Codes, bool RepackMeta, uint Stride = kStride, class Input>
inline void moe_accumulate(Input x, device uchar *w0, device uchar *w1, device uchar *meta, uint input_size,
                           uint origin, threadgroup half *stage, threadgroup half2 *tl, uint lane, uint step_begin,
                           uint step_end, thread float2 (&acc)[FN][FM]) {
  if (step_begin >= step_end) return;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = origin / QUANT_TILE_ROWS, plane_row = origin % QUANT_TILE_ROWS + lane;
  device uchar *c0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *c1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *cm = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  const auto header = [&](uint u) {
    return mma_meta<F, Codes && RepackMeta>(F::loadMeta(plane_group(cm, u, F::MetaBytes)));
  };
  typename F::Payload packed = F::load(plane_group(c0, step_begin, F::P0), plane_group(c1, step_begin, F::P1));
  MmaMeta<F, Codes && RepackMeta> hdr = header(step_begin / F::MetaGroups);
  for (uint step = step_begin; step < step_end; ++step) {
    uint2 v[FM][2];
    if constexpr (Early) load_inputs<FM>(x, input_size, step * kStep, l, v);
    else if (step % F::MetaGroups == 0) hdr = header(step / F::MetaGroups);
    moe_stage_group<F, Codes, Stride>(packed, hdr, ushort(step % F::MetaGroups), tl, stage + lane * Stride);
    if (step + 1 < step_end) {
      packed = F::load(plane_group(c0, step + 1, F::P0), plane_group(c1, step + 1, F::P1));
      if constexpr (Early)
        if ((step + 1) % F::MetaGroups == 0)
          hdr = header((step + 1) / F::MetaGroups);
    }
    if constexpr (!Early) load_inputs<FM>(x, input_size, step * kStep, l, v);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    mma_group<FM, (FM > 1)>(
        v,
        [&](uint i, uint j) {
          return *reinterpret_cast<threadgroup const half2 *>(stage + (l.fm + 8 * i) * Stride + l.fn + 8 * j);
        },
        acc);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Even/odd K-group column dot for 16 columns per simdgroup (kSplitWidth = 16): lanes 0-15 compute even groups 2k and
// lanes 16-31 compute odd groups 2k + 1 of the same 16 columns, adding even then odd so each column's fp32 sum has
// the exact sequential 0..groups-1 accumulation order of moe_mma_column and column_dot.
template <class F, ushort Rows, bool Codes, bool Fp4Raw, class RowAt>
inline void moe_mma_cold_pair_rows(RowAt row_at, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                                   device uchar *meta, uint first_column, uint lane, threadgroup half2 *tl,
                                   thread float (&sums)[Rows]) {
  static_assert(kSplitWidth == 16, "sixteen columns per simdgroup");
  static_assert(F::MetaGroups == 1 || F::MetaGroups % 2 == 0, "even/odd group pairs share a meta unit");
  const uint col_lane = lane % kSplitWidth, g_parity = lane / kSplitWidth;
  const uint column = first_column + col_lane;
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = 0.0f;
  constexpr bool Repack = kMmaColumnChunks<F, Codes>;
  const auto header = [&](uint u) {
    return mma_meta<F, Codes && Repack>(F::loadMeta(plane_group(tmeta, u, F::MetaBytes)));
  };
  typename F::Payload w{};
  MmaMeta<F, Codes && Repack> m{};
  if (g_parity < groups) {
    w = F::load(plane_group(tw0, g_parity, F::P0), plane_group(tw1, g_parity, F::P1));
    m = header(g_parity / F::MetaGroups);
  }
  for (uint g_base = 0; g_base < groups; g_base += 2) {
    const uint g = g_base + g_parity;
    float step_sum[Rows];
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) step_sum[r] = 0.0f;
    if (g < groups) {
      if constexpr (F::MetaGroups > 1)
        if (g_base % F::MetaGroups == 0 && g_base != 0) m = header(g / F::MetaGroups);
      half4 v[8];
      float2 fp4_scale = float2(0.0f);
      if constexpr (kFp4Raw<F, Fp4Raw>) {
        fp4_scale = F::coef(m, ushort(g % F::MetaGroups)).s;
#pragma unroll
        for (ushort c = 0; c < 4; ++c) {
          const uchar4 b = as_type<uchar4>(F::indices(F::chunk(w, c)));
          v[c] = half4(tl[b.x], tl[b.y]);
          v[4 + c] = half4(tl[b.z], tl[b.w]);
        }
      } else if constexpr (Repack) {
        mma_chunks<F, Codes>(w, m, ushort(g % F::MetaGroups), tl,
                             [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                               v[c] = lo;
                               v[4 + c] = hi;
                             });
      } else {
        dequant32_chunks<F>(w, m, ushort(g % F::MetaGroups), tl,
                            [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                              v[c] = lo;
                              v[4 + c] = hi;
                            });
      }
      if (g + 2 < groups) {
        w = F::load(plane_group(tw0, g + 2, F::P0), plane_group(tw1, g + 2, F::P1));
        if constexpr (F::MetaGroups == 1) m = header(g + 2);
      }
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        if (r >= rows) break;
        device const uint4 *xr = reinterpret_cast<device const uint4 *>(row_at(r) + g * 32);
        float sum = 0.0f, half_sums[2];
#pragma unroll
        for (ushort i = 0; i < 8; ++i) {
          const uint4 q = xr[i / 2];
          const float4 xv = float4(as_type<bfloat4>(i % 2 ? q.zw : q.xy)), wv = float4(v[i]);
          sum = sum + wv.x * xv.x;
          sum = sum + wv.y * xv.y;
          sum = sum + wv.z * xv.z;
          sum = sum + wv.w * xv.w;
          if (kFp4Raw<F, Fp4Raw> && (i == 3 || i == 7)) {
            half_sums[i / 4] = sum;
            sum = 0.0f;
          }
        }
        if constexpr (kFp4Raw<F, Fp4Raw>) sum = half_sums[0] * fp4_scale.x + half_sums[1] * fp4_scale.y;
        step_sum[r] = sum;
      }
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      const float odd = simd_shuffle_down(step_sum[r], kSplitWidth);
      sums[r] += step_sum[r];
      if (g_base + 1 < groups) sums[r] += odd;
    }
  }
}

template <class F, ushort Rows, bool Codes, bool Fp4Raw, class RowInput>
inline void moe_mma_cold_pair_column(RowInput row_input, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                                     device uchar *meta, uint first_column, uint lane, threadgroup half2 *tl,
                                     thread float (&sums)[Rows]) {
  if (Rows >= 2 && rows >= 2) {
    moe_mma_cold_pair_rows<F, Rows, Codes, Fp4Raw>(row_input, rows, input_size, w0, w1, meta, first_column, lane, tl,
                                                   sums);
    return;
  }
  for (ushort r = 0; r < Rows; ++r) {
    float one[1] = {0.0f};
    if (r < rows) {
      const auto x = row_input(r);
      moe_mma_cold_pair_rows<F, 1, Codes, Fp4Raw>([&](uint) { return x; }, 1, input_size, w0, w1, meta, first_column,
                                                  lane, tl, one);
    }
    sums[r] = one[0];
  }
}
// Runs body(integral_constant<uint, FM>) with the fewest 8-row fragments that hold a tile's live rows.
template <ushort Rows, class Body> inline void moe_mma_live_rows(uint rows, Body body) {
  if constexpr (Rows == 8) body(integral_constant<uint, 1>{});
  else if (rows <= 8) body(integral_constant<uint, 1>{});
  else if (rows <= 16) body(integral_constant<uint, 2>{});
  else if (rows <= 24) body(integral_constant<uint, 3>{});
  else body(integral_constant<uint, 4>{});
}

// The down pass: projection 2 of the tiles' experts over the intermediate into bf16 outputs. Threadgroup (x, y)
// computes 64 columns of tile y of the pass's range, two simdgroups of 32 columns each.
template <ushort Rows, uint Shared>
kernel void moe_expert_gguf_mma_down(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                     device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                                     device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                                     device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
                                     device const float *expert_scales [[buffer(8)]],
                                     constant MoeGgufExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint simd_lane [[thread_index_in_simdgroup]],
                                     uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
  threadgroup half2 tl[kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  device bfloat *x = input + ulong(tile.first_row) * p.input_size;
  const ulong out = ulong(tile.first_row) * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * kColumns, thread_index = simd_group * 32 + simd_lane;
  // A tile of at most GGUF_COLUMN_ROWS live rows runs the column tile (kernels/common/gguf_column_tile.h), as
  // moe_expert_gguf's does: a GEMV in registers without a stage or barrier, where the staged MMA tile's padded 8-row
  // steps and their per-step stage barrier bound a one- or two-row tile, not DRAM. A decode tile of a sparse route
  // (Qwen3.8-Flash-Next: ten of 512 experts a layer) is almost always such a tile. Only the formats of
  // moe_mma_column_format, each with its pair table (Q2_0's constant table, NVFP4's and IQ4_NL's codebooks):
  // measured on M1 Max, the column tile halves these tiles' time on Q2_0 but runs ~11% slower than the staged MMA
  // on IQ3_XXS, whose heavier weights and dequant outweigh the stage it skips; formats not measured stay on the
  // staged MMA.
  if (kMmaMoeColumnTiles && moe_mma_q20_pass<2>() && moe_column_tile(tiles, t) && s.format == FmtQ20::Id) {
    float sums[GGUF_COLUMN_ROWS];
    column_dot<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, p.input_size, s.w0, s.w1, s.meta, origin + simd_lane, 0,
                                             p.input_size / 32, tl, sums);
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * p.output_size + origin + simd_lane] = bfloat(sums[row] * scale);
    return;
  }
  if (kMmaMoeColumnTiles && moe_mma_grid_column_pass<Rows, 2>() && moe_column_tile(tiles, t) &&
      moe_mma_grid_column_format<Rows>(s.format)) {
    // The column formats but Q2_0 (moe_mma_grid_column_pass): the grids' constant tables, or NVFP4's and IQ4_NL's
    // pair tables, or a 4-bit linear format's codes (mma_pair_table), which every thread fills first.
    float sums[GGUF_COLUMN_ROWS];
    moe_mma_grid_column<Rows, 2>(s.format, [&](auto f) {
      typedef decltype(f) F;
      mma_pair_table<F, true>(tl, thread_index, GGUF_STAGED_THREADS);
      moe_mma_column<F, GGUF_COLUMN_ROWS, true>([&](uint r) { return x + ulong(r) * p.input_size; }, tile.rows,
                                                p.input_size, s.w0, s.w1, s.meta, origin + simd_lane, 0,
                                                p.input_size / 32, tl, sums);
    });
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * p.output_size + origin + simd_lane] = bfloat(sums[row] * scale);
    return;
  }
  moe_mma_live_rows<Rows>(tile.rows, [&](auto fragments) {
    constexpr uint FM = decltype(fragments)::value;
    float2 acc[FN][FM];
    zero(acc);
    // A 4-bit linear format takes its codes from the pair table (mma_pair_table), which its decode otherwise leaves
    // unused: a lookup for two codes, where making them halves took ~5 operations.
    moe_mma_formats<2>()(s.format, [&](auto f) {
      typedef decltype(f) F;
      mma_pair_table<F, true>(tl, thread_index, GGUF_STAGED_THREADS);
      moe_accumulate<F, FM, Rows == 8, true, Rows == 8>(x, s.w0, s.w1, s.meta, p.input_size, origin,
                                                        stage + simd_group * kSimdgroupStage, tl, simd_lane, 0,
                                                        p.input_size / kStep, acc);
    });
    // Reload the tile descriptor after the K loop so the 64-bit output offset and live row count are not held live
    // across accumulate.
    const MoeTileDescriptor dst = tiles[t];
    moe_mma_store(acc, sgmatrix::lane_map(simd_lane), dst.rows,
                  output + (ulong(dst.first_row) * p.output_size + origin), p.output_size,
                  [&](float v, uint, uint) { return bfloat(v * scale); });
  });
}
using MoeExpertGgufMmaDownKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                        device uchar *, device uchar *, device uchar *, device bfloat *,
                                        device const uint *, device const float *, constant MoeGgufExpertParams &, constant ulong *, uint2,
                                        uint, uint);
template [[host_name("moe_expert_gguf_mma_m8_down")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<8, 1>;
template [[host_name("moe_expert_gguf_mma_m32_down")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<32, 1>;
// Flint's shared expert of two slices (CompiledMoeRouting "_s2").
template [[host_name("moe_expert_gguf_mma_m8_down_s2")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<8, 2>;
template [[host_name("moe_expert_gguf_mma_m32_down_s2")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<32, 2>;

template [[host_name("moe_expert_gguf_mma_m8_down_s0")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<8, 0>;
template [[host_name("moe_expert_gguf_mma_m32_down_s0")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<32, 0>;

// Gate and up in one pass: the bindings and grid of moe_expert_gguf_m<rows>_gate_up (kernels/shared/moe_gguf.metal),
// threadgroup (x, y) a gate and an up simdgroup on the same 32 columns of tile y of the pass's range. The gate
// simdgroup parks bf16(gate) in its stage, which it no longer reads, and the up simdgroup writes bf16(up) * silu(gate)
// as gguf_epilogue<EpUpWithGate> does, so the intermediate is bitwise that of the gate and up passes apart.
//
// A column tile (moe_column_tile: an expert's only tile, of at most GGUF_COLUMN_ROWS live rows) runs each
// projection on the tile its own pass would take: the column tile for the formats of moe_mma_column_format, the 8-row
// MMA otherwise. Where Q2_0 gate and up both take the column tile, a lane runs its column's two chains interleaved
// (column_dot_pair), whose FMAs overlap and whose activation loads serve both; the even threadgroup's two simdgroups
// take its columns and the odd one's, which has none. On an M2 Max (38 cores), against the two passes, a layer of
// Qwen3.8-Flash-Next's shape (gguf-moe-benchmark flash-next) decodes 8 to 32 rows 3-16% faster in Q2_0 and 0.4-6%
// faster with IQ2_S or IQ3_XXS gate and up, and Flash-Next Q2_0's decode cycle is 3.2-4.4% shorter at one to four
// lanes. IQ2_XXS and IQ2_S gate and up run column_dot on their own simdgroups, which beat their pair at pooled routing
// (a verify's rows sharing their experts) on an M2 Max; their decode layer runs 8 to 32 rows 16-19% faster at random
// routing and 1-4% at pooled than on the 8-row MMA. Other tiles run the MMAs that hold their live rows.
template <ushort Rows, ushort Tables, uint Shared, bool Softcap = false, uint Routes = 0>
kernel void moe_expert_gguf_mma_gate_up(device bfloat *input [[buffer(0)]],
                                        device const MoeTileDescriptor *tiles [[buffer(1)]],
                                        device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]],
                                        device uchar *gsw1 [[buffer(4)]], device uchar *gsmeta [[buffer(5)]],
                                        device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
                                        device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]],
                                        device const uint *slots [[buffer(10)]],
                                        device const float *expert_scales [[buffer(11)]],
                                        constant MoeGgufGateUpParams &p [[buffer(12)]],
                                        constant ulong *chunks [[buffer(13)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint simd_lane [[thread_index_in_simdgroup]],
                                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
  threadgroup half2 tl[Tables * kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment gs = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.gate_routed_format, p.gate_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 0, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.up_routed_format, p.up_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 1, usw0, usw1, usmeta);
  const uint K = p.input_size, N = p.output_size;
  static_assert(!Routes || (Rows == 8 && Shared == 0), "direct input uses one routed fragment");
  device bfloat *x = Routes ? input : input + ulong(tile.first_row) * K;
  const ulong out = ulong(tile.first_row) * N;
  // A split pass's MOE_MMA_SPLIT threadgroups (moe_mma_split_format): the first runs an MMA tile, and of a column
  // tile each takes its part of the 32 columns.
  const bool split = moe_mma_split_pass<Rows, 4>();
  const uint tile_x = split ? group.x / MOE_MMA_SPLIT : group.x, part = split ? group.x % MOE_MMA_SPLIT : 0;
  const uint origin = tile_x * kColumns, thread_index = simd_group * 32 + simd_lane;
  const bool up = simd_group == 1;
  threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stage);
  // A column tile reads its rows where they are: ungrouped (Routes) through the tile's grouped routes. Ungrouped
  // tiles take the column tile only where both projections' formats run it on the grid path.
  const auto row_input = [&](uint r) -> device const bfloat * {
    if constexpr (Routes)
      return input + ulong(reinterpret_cast<device const uint *>(gsw0)[tile.first_row + r] / Routes) * K;
    else
      return x + ulong(r) * K;
  };
  const bool column = kMmaMoeColumnTiles && moe_column_tile(tiles, t) &&
                      (!Routes || (moe_mma_grid_column_format<Rows>(gs.format) &&
                                   moe_mma_grid_column_format<Rows>(us.format)));
  const bool q20 = moe_mma_q20_pass<4>() && column;
  const bool gate_column = q20 && gs.format == FmtQ20::Id, up_column = q20 && us.format == FmtQ20::Id;
  const bool grid = moe_mma_grid_column_pass<Rows, 4>() && column;
  const bool gate_grid = grid && moe_mma_grid_column_format<Rows>(gs.format);
  const bool up_grid = grid && moe_mma_grid_column_format<Rows>(us.format);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0);
  const auto product = [](float v, bfloat g) {
    const float u = float(bfloat(v));
    if constexpr (Softcap) return bfloat(SoftcappedSwiglu<4, 25>::value(u, float(g)));
    return bfloat(u * splash_silu(float(g)));
  };
  if (gate_column && up_column) {
    // As many simdgroups as the two passes' column tiles run: the even threadgroup's two take the odd one's columns
    // (N is a multiple of the passes' 64 columns, so every odd threadgroup has an even one).
    if (group.x % 2) return;
    // Q2_0 has no pair table, so tl is left unfilled here on purpose.
    const uint pair_column = origin + simd_group * kColumns + simd_lane;
    float g[GGUF_COLUMN_ROWS], u[GGUF_COLUMN_ROWS];
    column_dot_pair<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, K, gs.w0, gs.w1, gs.meta, us.w0, us.w1, us.meta,
                                                  pair_column, tl, g, u);
    const float gate_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 0);
    const float up_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 1);
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * N + pair_column] = product(u[row] * up_scale, bfloat(g[row] * gate_scale));
    return;
  }
  // Every thread fills the pair tables before one barrier, the up's in the second table where the formats differ.
  bool tables = false;
  moe_mma_formats<4>()(gs.format, [&](auto f) {
    tables |= moe_mma_pair_entries<decltype(f), Rows == 8>(tl, thread_index, GGUF_STAGED_THREADS);
  });
  if constexpr (Tables == 2)
    moe_mma_formats<4>()(us.format, [&](auto f) {
      tables |= moe_mma_pair_entries<decltype(f), Rows == 8>(tl + kQuantPairTableEntries, thread_index, GGUF_STAGED_THREADS);
    });
  if (tables) threadgroup_barrier(mem_flags::mem_threadgroup);
  const MoeGgufSegment s = up ? us : gs;
  threadgroup half2 *table = tl + (Tables == 2 && up ? kQuantPairTableEntries : 0);
  threadgroup half *my = stage + simd_group * kSimdgroupStage;
  const sgmatrix::Lane l = sgmatrix::lane_map(simd_lane);
  static_assert(Rows * kColumns * sizeof(bfloat) <= kSimdgroupStage * sizeof(half), "the gate fits a stage");
  // The up's output of an element of moe_mma_store, with the gate parked at the same row and column.
  const auto gated = [&](float v, uint row, uint column) {
    return product(v * scale, gate[l.fn * kColumns + l.fm + (row * kColumns + column)]);
  };
  if (split && column) {
    // Each simdgroup its projection's columns of the threadgroup's part; the gate parks bf16(gate) for the up.
    float sums[GGUF_COLUMN_ROWS];
    const uint first = origin + part * kSplitWidth;
    moe_mma_split_column<Rows, 4>(s.format, row_input, tile.rows, K, s, first, simd_lane, table, sums);
    if (!up && simd_lane < kSplitWidth)
      for (uint row = 0; row < tile.rows; ++row) gate[row * kColumns + simd_lane] = bfloat(sums[row] * scale);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up && simd_lane < kSplitWidth)
      for (uint row = 0; row < tile.rows; ++row)
        output[out + ulong(row) * N + first + simd_lane] = product(sums[row] * scale, gate[row * kColumns + simd_lane]);
    return;
  }
  if (split && part) return;
  if (column) {
    // At most GGUF_COLUMN_ROWS live rows, one fragment. Each simdgroup sums its projection on its own tile, the
    // gate parks bf16(gate) in its stage, and both meet at the one barrier before the up writes the products: the
    // simdgroups may take different tiles (a shared expert of Q2_0 gate and another up format), so neither tile's
    // branch holds a barrier of its own.
    const bool on_column = up ? up_column : gate_column;
    float sums[GGUF_COLUMN_ROWS];
    float2 acc[FN][1];
    const bool on_grid = up ? up_grid : gate_grid, on_dot = on_column || on_grid;
    if (on_column) {
      column_dot<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, K, s.w0, s.w1, s.meta, origin + simd_lane, 0, K / 32,
                                               table, sums);
    } else if (on_grid) {
      moe_mma_grid_column<Rows, 4>(s.format, [&](auto f) {
        moe_mma_column<decltype(f), GGUF_COLUMN_ROWS, true>(row_input, tile.rows, K, s.w0, s.w1, s.meta,
                                                            origin + simd_lane, 0, K / 32, table, sums);
      });
    } else {
      zero(acc);
      moe_mma_formats<4>()(s.format, [&](auto f) {
        moe_accumulate<decltype(f), 1, Rows == 8, Rows == 8, Rows == 8>(x, s.w0, s.w1, s.meta, K, origin, my, table,
                                                                   simd_lane, 0, K / kStep, acc);
      });
    }
    if (!up) {
      if (on_dot)
        for (uint row = 0; row < tile.rows; ++row) gate[row * kColumns + simd_lane] = bfloat(sums[row] * scale);
      else
        elements(acc, l, [&](uint row, uint column, float v) { gate[row * kColumns + column] = bfloat(v * scale); });
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!up) return;
    if (on_dot)
      for (uint row = 0; row < tile.rows; ++row)
        output[out + ulong(row) * N + origin + simd_lane] = product(sums[row] * scale, gate[row * kColumns + simd_lane]);
    else
      moe_mma_store(acc, l, tile.rows, output + (out + origin), N, gated);
    return;
  }
  // Both simdgroups run the MMAs of the tile's live rows, which the tile gives them alike.
  const auto inputs = moe_mma_inputs<Routes>(input, gsw0, tile, K, l);
  moe_mma_live_rows<Rows>(tile.rows, [&](auto fragments) {
    constexpr uint FM = decltype(fragments)::value;
    float2 acc[FN][FM];
    zero(acc);
    moe_mma_formats<4>()(s.format, [&](auto f) {
      moe_accumulate<decltype(f), FM, Rows == 8, Rows == 8, Rows == 8>(inputs, s.w0, s.w1, s.meta, K, origin, my, table,
                                                                  simd_lane, 0, K / kStep, acc);
    });
    if (!up) elements(acc, l, [&](uint row, uint column, float v) { gate[row * kColumns + column] = bfloat(v * scale); });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up) {
      // Reload the tile descriptor after the K loop so the 64-bit output offset and live row count are not held live
      // across accumulate.
      const MoeTileDescriptor dst = tiles[t];
      moe_mma_store(acc, l, dst.rows, output + (ulong(dst.first_row) * N + origin), N, gated);
    }
  });
}
using MoeExpertGgufMmaGateUpKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                          device uchar *, device uchar *, device uchar *, device uchar *,
                                          device uchar *, device uchar *, device bfloat *, device const uint *,
                                          device const float *, constant MoeGgufGateUpParams &, constant ulong *, uint2, uint, uint);
#define MOE_MMA_GATE_UP(R)                                                                                      \
  template [[host_name("moe_expert_gguf_mma_m" #R "_gate_up")]] kernel MoeExpertGgufMmaGateUpKernel            \
      moe_expert_gguf_mma_gate_up<R, 1, 1>;                                                                     \
  template [[host_name("moe_expert_gguf_mma_m" #R "_gate_up_mixed")]] kernel MoeExpertGgufMmaGateUpKernel      \
      moe_expert_gguf_mma_gate_up<R, 2, 1>;                                                                     \
  template [[host_name("moe_expert_gguf_mma_m" #R "_gate_up_s2")]] kernel MoeExpertGgufMmaGateUpKernel         \
      moe_expert_gguf_mma_gate_up<R, 1, 2>;                                                                     \
  template [[host_name("moe_expert_gguf_mma_m" #R "_gate_up_mixed_s2")]] kernel MoeExpertGgufMmaGateUpKernel   \
      moe_expert_gguf_mma_gate_up<R, 2, 2>;
MOE_MMA_GATE_UP(8)
MOE_MMA_GATE_UP(32)
#undef MOE_MMA_GATE_UP

template [[host_name("moe_expert_gguf_mma_m8_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 1, 0, true>;
template [[host_name("moe_expert_gguf_mma_m8_gate_up_s0_softcap4_25_routed8")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 1, 0, true, 8>;
template [[host_name("moe_expert_gguf_mma_m32_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<32, 1, 0, true>;
template [[host_name("moe_expert_gguf_mma_m8_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 2, 0, true>;
template [[host_name("moe_expert_gguf_mma_m32_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<32, 2, 0, true>;

// Dedicated zero-stage cold (1-2 live row) and dedicated hot (3-8 live row MMA without column branches) passes for
// Apple7/8 M8 decode (MOE_GROUP_COLD_SPLIT). Cold gate/up runs 16 columns per threadgroup (32 TGs per 512-column tile)
// with all 32 lanes of each simdgroup active and zero dead split threadgroups; cold down runs 64 columns per
// threadgroup without the 5 KiB MMA weight stage.
template <uint Shared>
kernel void moe_expert_gguf_mma_cold_down(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]], device uchar *sw1 [[buffer(4)]],
    device uchar *smeta [[buffer(5)]], device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
    device const float *expert_scales [[buffer(8)]], constant MoeGgufExpertParams &p [[buffer(9)]],
    constant ulong *chunks [[buffer(10)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half2 tl[kQuantPairTableEntries];
#ifdef SPLASH_MMA_STAGED_TILES
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
#endif
  const uint t = moe_cold_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_cold_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  device bfloat *x = input + ulong(tile.first_row) * p.input_size;
  const ulong out = ulong(tile.first_row) * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * kColumns, thread_index = simd_group * 32 + simd_lane;
#ifdef SPLASH_MMA_STAGED_TILES
  if (!kMmaMoeColumnTiles) {
    float2 acc[FN][1];
    zero(acc);
    moe_mma_formats<2>()(s.format, [&](auto f) {
      typedef decltype(f) F;
      mma_pair_table<F, true>(tl, thread_index, GGUF_STAGED_THREADS);
      moe_accumulate<F, 1, true, true, true>(x, s.w0, s.w1, s.meta, p.input_size, origin,
                                             stage + simd_group * kSimdgroupStage, tl, simd_lane, 0,
                                             p.input_size / kStep, acc);
    });
    const MoeTileDescriptor dst = tiles[t];
    moe_mma_store(acc, sgmatrix::lane_map(simd_lane), dst.rows,
                  output + (ulong(dst.first_row) * p.output_size + origin), p.output_size,
                  [&](float v, uint, uint) { return bfloat(v * scale); });
    return;
  }
#endif
  if (moe_mma_q20_pass<2>() && s.format == FmtQ20::Id) {
    float sums[GGUF_COLUMN_ROWS];
    column_dot<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, p.input_size, s.w0, s.w1, s.meta, origin + simd_lane, 0,
                                         p.input_size / 32, tl, sums);
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * p.output_size + origin + simd_lane] = bfloat(sums[row] * scale);
    return;
  }
  float sums[GGUF_COLUMN_ROWS];
  moe_mma_grid_column<8, 2>(s.format, [&](auto f) {
    typedef decltype(f) F;
    mma_pair_table<F, true>(tl, thread_index, GGUF_STAGED_THREADS);
    moe_mma_column<F, GGUF_COLUMN_ROWS, true>([&](uint r) { return x + ulong(r) * p.input_size; }, tile.rows,
                                              p.input_size, s.w0, s.w1, s.meta, origin + simd_lane, 0,
                                              p.input_size / 32, tl, sums);
  });
  for (uint row = 0; row < tile.rows; ++row)
    output[out + ulong(row) * p.output_size + origin + simd_lane] = bfloat(sums[row] * scale);
}

template [[host_name("moe_expert_gguf_mma_cold_down")]] kernel MoeExpertGgufMmaDownKernel
    moe_expert_gguf_mma_cold_down<1>;
template [[host_name("moe_expert_gguf_mma_cold_down_s2")]] kernel MoeExpertGgufMmaDownKernel
    moe_expert_gguf_mma_cold_down<2>;
template [[host_name("moe_expert_gguf_mma_cold_down_s0")]] kernel MoeExpertGgufMmaDownKernel
    moe_expert_gguf_mma_cold_down<0>;

template <uint Shared>
kernel void moe_expert_gguf_mma_m8_hot_down(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]], device uchar *sw1 [[buffer(4)]],
    device uchar *smeta [[buffer(5)]], device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
    device const float *expert_scales [[buffer(8)]], constant MoeGgufExpertParams &p [[buffer(9)]],
    constant ulong *chunks [[buffer(10)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
  threadgroup half2 tl[kQuantPairTableEntries];
  const uint t = moe_hot_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_hot_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  device bfloat *x = input + ulong(tile.first_row) * p.input_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * kColumns, thread_index = simd_group * 32 + simd_lane;
  float2 acc[FN][1];
  zero(acc);
  moe_mma_formats<2>()(s.format, [&](auto f) {
    typedef decltype(f) F;
    mma_pair_table<F, true>(tl, thread_index, GGUF_STAGED_THREADS);
    moe_accumulate<F, 1, true, true, true>(x, s.w0, s.w1, s.meta, p.input_size, origin,
                                           stage + simd_group * kSimdgroupStage, tl, simd_lane, 0,
                                           p.input_size / kStep, acc);
  });
  const MoeTileDescriptor dst = tiles[t];
  moe_mma_store(acc, sgmatrix::lane_map(simd_lane), dst.rows,
                output + (ulong(dst.first_row) * p.output_size + origin), p.output_size,
                [&](float v, uint, uint) { return bfloat(v * scale); });
}

template [[host_name("moe_expert_gguf_mma_m8_hot_down")]] kernel MoeExpertGgufMmaDownKernel
    moe_expert_gguf_mma_m8_hot_down<1>;
template [[host_name("moe_expert_gguf_mma_m8_hot_down_s2")]] kernel MoeExpertGgufMmaDownKernel
    moe_expert_gguf_mma_m8_hot_down<2>;
template [[host_name("moe_expert_gguf_mma_m8_hot_down_s0")]] kernel MoeExpertGgufMmaDownKernel
    moe_expert_gguf_mma_m8_hot_down<0>;

template <ushort Tables, uint Shared, bool Softcap = false>
kernel void moe_expert_gguf_mma_cold_gate_up(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]], device uchar *gsw1 [[buffer(4)]],
    device uchar *gsmeta [[buffer(5)]], device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
    device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]], device const uint *slots [[buffer(10)]],
    device const float *expert_scales [[buffer(11)]], constant MoeGgufGateUpParams &p [[buffer(12)]],
    constant ulong *chunks [[buffer(13)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half2 tl[Tables * kQuantPairTableEntries];
  threadgroup bfloat gate[GGUF_COLUMN_ROWS * kSplitWidth];
#ifdef SPLASH_MMA_STAGED_TILES
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
#endif
  const uint t = moe_cold_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_cold_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment gs = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.gate_routed_format, p.gate_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 0, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.up_routed_format, p.up_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 1, usw0, usw1, usmeta);
  const uint K = p.input_size, N = p.output_size;
  device bfloat *x = input + ulong(tile.first_row) * K;
  const ulong out = ulong(tile.first_row) * N;
  const uint thread_index = simd_group * 32 + simd_lane;
  const bool up = simd_group == 1;
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0);
  const auto product = [](float v, bfloat g) {
    const float u = float(bfloat(v));
    if constexpr (Softcap) return bfloat(SoftcappedSwiglu<4, 25>::value(u, float(g)));
    return bfloat(u * splash_silu(float(g)));
  };
  bool tables = false;
  const bool split = moe_mma_split_pass<8, 4>();
  moe_mma_formats<4>()(gs.format, [&](auto f) {
    tables |= moe_mma_pair_entries<decltype(f), true>(tl, thread_index, GGUF_STAGED_THREADS);
  });
  if constexpr (Tables == 2)
    moe_mma_formats<4>()(us.format, [&](auto f) {
      tables |=
          moe_mma_pair_entries<decltype(f), true>(tl + kQuantPairTableEntries, thread_index, GGUF_STAGED_THREADS);
    });
  if (tables) threadgroup_barrier(mem_flags::mem_threadgroup);
  const MoeGgufSegment s = up ? us : gs;
  threadgroup half2 *table = tl + (Tables == 2 && up ? kQuantPairTableEntries : 0);
#ifdef SPLASH_MMA_STAGED_TILES
  if (!kMmaMoeColumnTiles) {
    if (group.x % 2) return;
    const uint origin = (group.x / 2) * kColumns;
    const sgmatrix::Lane l = sgmatrix::lane_map(simd_lane);
    threadgroup bfloat *staged_gate = reinterpret_cast<threadgroup bfloat *>(stage);
    float2 acc[FN][1];
    zero(acc);
    moe_mma_formats<4>()(s.format, [&](auto f) {
      moe_accumulate<decltype(f), 1, true, true, true>(x, s.w0, s.w1, s.meta, K, origin,
                                                           stage + simd_group * kSimdgroupStage, table, simd_lane, 0,
                                                           K / kStep, acc);
    });
    if (!up)
      elements(acc, l, [&](uint row, uint column, float v) { staged_gate[row * kColumns + column] = bfloat(v * scale); });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up) {
      const MoeTileDescriptor dst = tiles[t];
      moe_mma_store(acc, l, dst.rows, output + (ulong(dst.first_row) * N + origin), N, [&](float v, uint row, uint col) {
        return product(v * scale, staged_gate[l.fn * kColumns + l.fm + (row * kColumns + col)]);
      });
    }
    return;
  }
#endif
  const uint first = group.x * kSplitWidth;
  const auto row_input = [&](uint r) -> device const bfloat * { return x + ulong(r) * K; };
  float sums[GGUF_COLUMN_ROWS];
  if (split) {
    moe_mma_split_column<8, 4>(s.format, row_input, tile.rows, K, s, first, simd_lane, table, sums);
  } else {
    moe_mma_formats<4>()(s.format, [&](auto f) {
      typedef decltype(f) F;
      if constexpr (moe_mma_column_format(F::Id, 8))
        moe_mma_cold_pair_column<F, GGUF_COLUMN_ROWS, true, F::Id != FmtQ20::Id>(row_input, tile.rows, K, s.w0, s.w1,
                                                                                 s.meta, first, simd_lane, table, sums);
    });
  }
  if (!up && simd_lane < kSplitWidth)
    for (uint row = 0; row < tile.rows; ++row) gate[row * kSplitWidth + simd_lane] = bfloat(sums[row] * scale);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (up && simd_lane < kSplitWidth)
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * N + first + simd_lane] = product(sums[row] * scale, gate[row * kSplitWidth + simd_lane]);
}

template <ushort Tables, uint Shared, bool Softcap = false>
kernel void moe_expert_gguf_mma_m8_hot_gate_up(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]], device uchar *gsw1 [[buffer(4)]],
    device uchar *gsmeta [[buffer(5)]], device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
    device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]], device const uint *slots [[buffer(10)]],
    device const float *expert_scales [[buffer(11)]], constant MoeGgufGateUpParams &p [[buffer(12)]],
    constant ulong *chunks [[buffer(13)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
  threadgroup half2 tl[Tables * kQuantPairTableEntries];
  const uint t = moe_hot_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_hot_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment gs = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.gate_routed_format, p.gate_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 0, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.up_routed_format, p.up_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 1, usw0, usw1, usmeta);
  const uint K = p.input_size, N = p.output_size;
  device bfloat *x = input + ulong(tile.first_row) * K;
  const uint origin = group.x * kColumns, thread_index = simd_group * 32 + simd_lane;
  const bool up = simd_group == 1;
  threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stage);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0);
  const auto product = [](float v, bfloat g) {
    const float u = float(bfloat(v));
    if constexpr (Softcap) return bfloat(SoftcappedSwiglu<4, 25>::value(u, float(g)));
    return bfloat(u * splash_silu(float(g)));
  };
  bool tables = false;
  moe_mma_formats<4>()(gs.format, [&](auto f) {
    tables |= moe_mma_pair_entries<decltype(f), true>(tl, thread_index, GGUF_STAGED_THREADS);
  });
  if constexpr (Tables == 2)
    moe_mma_formats<4>()(us.format, [&](auto f) {
      tables |=
          moe_mma_pair_entries<decltype(f), true>(tl + kQuantPairTableEntries, thread_index, GGUF_STAGED_THREADS);
    });
  if (tables) threadgroup_barrier(mem_flags::mem_threadgroup);
  const MoeGgufSegment s = up ? us : gs;
  threadgroup half2 *table = tl + (Tables == 2 && up ? kQuantPairTableEntries : 0);
  threadgroup half *my = stage + simd_group * kSimdgroupStage;
  const sgmatrix::Lane l = sgmatrix::lane_map(simd_lane);
  float2 acc[FN][1];
  zero(acc);
  moe_mma_formats<4>()(s.format, [&](auto f) {
    moe_accumulate<decltype(f), 1, true, true, true>(x, s.w0, s.w1, s.meta, K, origin, my, table, simd_lane, 0,
                                                     K / kStep, acc);
  });
  if (!up) elements(acc, l, [&](uint row, uint column, float v) { gate[row * kColumns + column] = bfloat(v * scale); });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (up) {
    const MoeTileDescriptor dst = tiles[t];
    moe_mma_store(acc, l, dst.rows, output + (ulong(dst.first_row) * N + origin), N, [&](float v, uint row, uint col) {
      return product(v * scale, gate[l.fn * kColumns + l.fm + (row * kColumns + col)]);
    });
  }
}

#define MOE_MMA_COLD_HOT_GATE_UP(Prefix, Fn)                                                                     \
  template [[host_name(Prefix "_gate_up")]] kernel MoeExpertGgufMmaGateUpKernel Fn<1, 1>;                        \
  template [[host_name(Prefix "_gate_up_mixed")]] kernel MoeExpertGgufMmaGateUpKernel Fn<2, 1>;                  \
  template [[host_name(Prefix "_gate_up_s2")]] kernel MoeExpertGgufMmaGateUpKernel Fn<1, 2>;                     \
  template [[host_name(Prefix "_gate_up_mixed_s2")]] kernel MoeExpertGgufMmaGateUpKernel Fn<2, 2>;               \
  template [[host_name(Prefix "_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufMmaGateUpKernel Fn<1, 0, true>;   \
  template [[host_name(Prefix "_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufMmaGateUpKernel Fn<2, 0, true>;
MOE_MMA_COLD_HOT_GATE_UP("moe_expert_gguf_mma_cold", moe_expert_gguf_mma_cold_gate_up)
MOE_MMA_COLD_HOT_GATE_UP("moe_expert_gguf_mma_m8_hot", moe_expert_gguf_mma_m8_hot_gate_up)

// 64-row 4-simdgroup (128-thread) shared-stage MMA prefill tiles for Apple7/8 (MoeExpertTile::M64): two 32-row halves
// (half_m = simd_group >> 1, rows [0..31] and [32..63]) by two 32-column or gate/up projection halves
// (half_n = simd_group & 1) sharing one 4,608 B weight stage[64 * 36] so every simdgroup holds FM <= 4, FN = 4 (<= 80
// registers, 5 threadgroups = 640 threads per Apple8 core). Tail tiles with tile.rows <= 32 keep half_m == 1 idle on
// activation loads, MMAs and stores while half_m == 0 runs the fewest 8-row fragments that hold tile.rows.
constant constexpr uint kMoeM64Threads = 128;
constant constexpr uint kMoeM64Stride = 36;
constant constexpr uint kMoeM64SimdgroupStage = kColumns * kMoeM64Stride;
constant constexpr uint kMoeM64Stage = GGUF_TILE_COLUMNS * kMoeM64Stride;
static_assert(64 * kColumns * sizeof(bfloat) <= kMoeM64Stage * sizeof(half), "64-row gate fits the shared stage");

inline uint moe_m64_lane_offset(sgmatrix::Lane l) { return l.fm * kMoeM64Stride + l.fn; }
inline half2 moe_m64_staged(threadgroup const half *mine, uint i, uint j) {
  return *reinterpret_cast<threadgroup const half2 *>(mine + 8 * i * kMoeM64Stride + 8 * j);
}

template <class F, uint FM>
inline void moe_m64_accumulate(device const bfloat *x_half, bool owns, device uchar *w0, device uchar *w1,
                               device uchar *meta, uint input_size, uint col_origin, threadgroup half *stage,
                               threadgroup half2 *tl, uint lane, uint simd_group, thread float2 (&acc)[FN][FM]) {
  const uint step_end = input_size / kStep;
  if (step_end == 0) return;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint half_n = simd_group & 1, half_m = simd_group >> 1;
  const bool stages = half_m == 0;
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = col_origin / QUANT_TILE_ROWS, plane_row = col_origin % QUANT_TILE_ROWS + lane;
  constexpr bool Indexed = F::MetaGroups > 1;
  uint o = plane_tile * groups * QUANT_TILE_ROWS + plane_row;
  device uchar *c0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *c1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *cm = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  const auto payload = [&](uint step) {
    if constexpr (Indexed) return F::load(plane_entry<F::P0>(w0, o), plane_entry<F::P1>(w1, o));
    else return F::load(plane_group(c0, step, F::P0), plane_group(c1, step, F::P1));
  };
  const auto header = [&](uint step) {
    constexpr uint T = QUANT_TILE_ROWS;
    if constexpr (Indexed) return F::loadMeta(plane_entry<F::MetaBytes>(meta, o / T / F::MetaGroups * T + o % T));
    else return F::loadMeta(plane_group(cm, step / F::MetaGroups, F::MetaBytes));
  };
  typename F::Payload packed;
  typename F::Meta hdr;
  if (stages) {
    packed = payload(0);
    hdr = header(0);
  }
  threadgroup half *my_stage = stage + half_n * kMoeM64SimdgroupStage;
  for (uint step = 0; step < step_end; ++step) {
    if (stages) {
      if constexpr (F::MetaGroups > 1)
        if (step % F::MetaGroups == 0 && step != 0) hdr = header(step);
      moe_stage_group<F, false>(packed, hdr, ushort(step % F::MetaGroups), tl, my_stage + lane * kMoeM64Stride);
      o += QUANT_TILE_ROWS;
      if (step + 1 < step_end) {
        packed = payload(step + 1);
        if constexpr (F::MetaGroups == 1) hdr = header(step + 1);
      }
    }
    uint2 v[FM][2];
    load_inputs<FM>(x_half, input_size, step * kStep, l, v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (owns) {
      threadgroup const half *mine = my_stage + moe_m64_lane_offset(l);
      mma_group<FM, false>(v, [&](uint i, uint j) { return moe_m64_staged(mine, i, j); }, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <uint Shared>
kernel void moe_expert_gguf_mma_m64_down(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]], device uchar *sw1 [[buffer(4)]],
    device uchar *smeta [[buffer(5)]], device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
    device const float *expert_scales [[buffer(8)]], constant MoeGgufExpertParams &p [[buffer(9)]],
    constant ulong *chunks [[buffer(10)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kMoeM64Stage];
  threadgroup half2 tl[kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, smeta);
  device bfloat *x = input + ulong(tile.first_row) * p.input_size;
  const uint half_n = simd_group & 1, half_m = simd_group >> 1;
  const uint origin = group.x * GGUF_TILE_COLUMNS + half_n * kColumns, thread_index = simd_group * 32 + simd_lane;
  if (kMmaMoeColumnTiles && moe_mma_q20_pass<2>() && moe_column_tile(tiles, t) && s.format == FmtQ20::Id) {
    if (half_m) return;
    const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
    float sums[GGUF_COLUMN_ROWS];
    column_dot<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, p.input_size, s.w0, s.w1, s.meta, origin + simd_lane, 0,
                                         p.input_size / 32, tl, sums);
    const ulong out = ulong(tile.first_row) * p.output_size;
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * p.output_size + origin + simd_lane] = bfloat(sums[row] * scale);
    return;
  }
  bool tables = false;
  moe_mma_formats<2>()(s.format, [&](auto f) {
    tables |= quant_pair_entries<decltype(f)>(tl, thread_index, kMoeM64Threads);
  });
  if (tables) threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool owns = half_m == 0 || tile.rows > 32;
  device const bfloat *x_half = x + ulong(owns ? half_m * 32 : 0) * p.input_size;
  moe_mma_live_rows<32>(tile.rows, [&](auto fragments) {
    constexpr uint FM = decltype(fragments)::value;
    float2 acc[FN][FM];
    zero(acc);
    moe_mma_formats<2>()(s.format, [&](auto f) {
      typedef decltype(f) F;
      moe_m64_accumulate<F, FM>(x_half, owns, s.w0, s.w1, s.meta, p.input_size, origin, stage, tl, simd_lane,
                                simd_group, acc);
    });
    if (!owns) return;
    const MoeTileDescriptor dst = tiles[t];
    const float scale = moe_expert_scale(expert_scales, dst.expert, p.experts, 2);
    const uint row_offset = half_m * 32;
    const uint live = dst.rows > row_offset ? min(dst.rows - row_offset, 32u) : 0u;
    moe_mma_store(acc, sgmatrix::lane_map(simd_lane), live,
                  output + (ulong(dst.first_row + row_offset) * p.output_size + origin), p.output_size,
                  [&](float v, uint, uint) { return bfloat(v * scale); });
  });
}

template [[host_name("moe_expert_gguf_mma_m64_down")]] kernel MoeExpertGgufMmaDownKernel
    moe_expert_gguf_mma_m64_down<1>;
template [[host_name("moe_expert_gguf_mma_m64_down_s2")]] kernel MoeExpertGgufMmaDownKernel
    moe_expert_gguf_mma_m64_down<2>;
template [[host_name("moe_expert_gguf_mma_m64_down_s0")]] kernel MoeExpertGgufMmaDownKernel
    moe_expert_gguf_mma_m64_down<0>;

template <ushort Tables, uint Shared, bool Softcap = false>
kernel void moe_expert_gguf_mma_m64_gate_up(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]], device uchar *gsw1 [[buffer(4)]],
    device uchar *gsmeta [[buffer(5)]], device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
    device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]], device const uint *slots [[buffer(10)]],
    device const float *expert_scales [[buffer(11)]], constant MoeGgufGateUpParams &p [[buffer(12)]],
    constant ulong *chunks [[buffer(13)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kMoeM64Stage];
  threadgroup half2 tl[Tables * kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const uint K = p.input_size, N = p.output_size;
  device bfloat *x = input + ulong(tile.first_row) * K;
  const uint half_n = simd_group & 1, half_m = simd_group >> 1;
  const bool up = half_n == 1;
  const uint origin = group.x * kColumns, thread_index = simd_group * 32 + simd_lane;
  const auto product = [](float v, bfloat g) {
    const float u = float(bfloat(v));
    if constexpr (Softcap) return bfloat(SoftcappedSwiglu<4, 25>::value(u, float(g)));
    return bfloat(u * splash_silu(float(g)));
  };
  const uint gs_format = tile.expert >= p.experts ? p.gate_shared_format : p.gate_routed_format;
  const uint us_format = tile.expert >= p.experts ? p.up_shared_format : p.up_routed_format;
  if (kMmaMoeColumnTiles && moe_mma_q20_pass<4>() && moe_column_tile(tiles, t) &&
      (gs_format == FmtQ20::Id || us_format == FmtQ20::Id)) {
    const MoeGgufSegment gs = moe_gguf_segment<Shared>(tile.expert, p.experts, K, N, p.gate_routed_format,
                                                       p.gate_shared_format, slots, chunks, p.floor_slots,
                                                       p.chunk_slots, 0, gsw0, gsw1, gsmeta);
    const MoeGgufSegment us = moe_gguf_segment<Shared>(tile.expert, p.experts, K, N, p.up_routed_format,
                                                       p.up_shared_format, slots, chunks, p.floor_slots,
                                                       p.chunk_slots, 1, usw0, usw1, usmeta);
    if (gs_format == FmtQ20::Id && us_format == FmtQ20::Id) {
      if (half_m || group.x % 2) return;
      const uint pair_column = origin + half_n * kColumns + simd_lane;
      float g[GGUF_COLUMN_ROWS], u[GGUF_COLUMN_ROWS];
      column_dot_pair<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, K, gs.w0, gs.w1, gs.meta, us.w0, us.w1, us.meta,
                                                pair_column, tl, g, u);
      const float gate_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 0);
      const float up_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 1);
      const ulong out = ulong(tile.first_row) * N;
      for (uint row = 0; row < tile.rows; ++row)
        output[out + ulong(row) * N + pair_column] = product(u[row] * up_scale, bfloat(g[row] * gate_scale));
      return;
    }
    bool tables = false;
    moe_mma_formats<4>()(gs_format, [&](auto f) {
      tables |= quant_pair_entries<decltype(f)>(tl, thread_index, kMoeM64Threads);
    });
    if constexpr (Tables == 2)
      moe_mma_formats<4>()(us_format, [&](auto f) {
        tables |= quant_pair_entries<decltype(f)>(tl + kQuantPairTableEntries, thread_index, kMoeM64Threads);
      });
    if (tables) threadgroup_barrier(mem_flags::mem_threadgroup);
    const MoeGgufSegment s = up ? us : gs;
    threadgroup half2 *table = tl + (Tables == 2 && up ? kQuantPairTableEntries : 0);
    const sgmatrix::Lane l = sgmatrix::lane_map(simd_lane);
    threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stage);
    const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0);
    const bool on_column = (up ? us_format : gs_format) == FmtQ20::Id;
    float sums[GGUF_COLUMN_ROWS];
    float2 acc[FN][1];
    zero(acc);
    if (half_m == 0) {
      if (on_column) {
        column_dot<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, K, s.w0, s.w1, s.meta, origin + simd_lane, 0, K / 32, table,
                                             sums);
      } else {
        moe_mma_formats<4>()(s.format, [&](auto f) {
          moe_accumulate<decltype(f), 1, false, false, false, kMoeM64Stride>(
              x, s.w0, s.w1, s.meta, K, origin, stage + half_n * kMoeM64SimdgroupStage, table, simd_lane, 0, K / kStep,
              acc);
        });
      }
      if (!up) {
        if (on_column)
          for (uint row = 0; row < tile.rows; ++row) gate[row * kColumns + simd_lane] = bfloat(sums[row] * scale);
        else
          elements(acc, l, [&](uint row, uint col, float v) { gate[row * kColumns + col] = bfloat(v * scale); });
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (half_m || !up) return;
    const ulong out = ulong(tile.first_row) * N;
    if (on_column)
      for (uint row = 0; row < tile.rows; ++row)
        output[out + ulong(row) * N + origin + simd_lane] =
            product(sums[row] * scale, gate[row * kColumns + simd_lane]);
    else
      moe_mma_store(acc, l, tile.rows, output + (out + origin), N, [&](float v, uint row, uint col) {
        return product(v * scale, gate[l.fn * kColumns + l.fm + (row * kColumns + col)]);
      });
    return;
  }
  bool tables = false;
  moe_mma_formats<4>()(gs_format, [&](auto f) {
    tables |= quant_pair_entries<decltype(f)>(tl, thread_index, kMoeM64Threads);
  });
  if constexpr (Tables == 2)
    moe_mma_formats<4>()(us_format, [&](auto f) {
      tables |= quant_pair_entries<decltype(f)>(tl + kQuantPairTableEntries, thread_index, kMoeM64Threads);
    });
  if (tables) threadgroup_barrier(mem_flags::mem_threadgroup);
  const MoeGgufSegment s =
      up ? moe_gguf_segment<Shared>(tile.expert, p.experts, K, N, p.up_routed_format, p.up_shared_format, slots, chunks,
                                    p.floor_slots, p.chunk_slots, 1, usw0, usw1, usmeta)
         : moe_gguf_segment<Shared>(tile.expert, p.experts, K, N, p.gate_routed_format, p.gate_shared_format, slots,
                                    chunks, p.floor_slots, p.chunk_slots, 0, gsw0, gsw1, gsmeta);
  threadgroup half2 *table = tl + (Tables == 2 && up ? kQuantPairTableEntries : 0);
  const sgmatrix::Lane l = sgmatrix::lane_map(simd_lane);
  threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stage);
  const bool owns = half_m == 0 || tile.rows > 32;
  device const bfloat *x_half = x + ulong(owns ? half_m * 32 : 0) * K;
  moe_mma_live_rows<32>(tile.rows, [&](auto fragments) {
    constexpr uint FM = decltype(fragments)::value;
    float2 acc[FN][FM];
    zero(acc);
    if constexpr (Tables == 1) {
      moe_mma_formats<2>()(gs_format, [&](auto f) {
        moe_m64_accumulate<decltype(f), FM>(x_half, owns, s.w0, s.w1, s.meta, K, origin, stage, table, simd_lane,
                                            simd_group, acc);
      });
    } else if (gs_format == us_format) {
      moe_mma_formats<4>()(gs_format, [&](auto f) {
        moe_m64_accumulate<decltype(f), FM>(x_half, owns, s.w0, s.w1, s.meta, K, origin, stage, table, simd_lane,
                                            simd_group, acc);
      });
    } else {
      const uint step_end = K / kStep, groups = K / 32;
      const uint plane_tile = origin / QUANT_TILE_ROWS, plane_row = origin % QUANT_TILE_ROWS + simd_lane;
      threadgroup half *my_stage = stage + half_n * kMoeM64SimdgroupStage;
      for (uint step = 0; step < step_end; ++step) {
        if (half_m == 0) {
          moe_mma_formats<4>()(s.format, [&](auto f) {
            typedef decltype(f) F;
            const uint units = groups / F::MetaGroups;
            device uchar *c0 = s.w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
            device uchar *c1 = s.w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
            device uchar *cm = s.meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
            const typename F::Payload packed =
                F::load(plane_group(c0, step, F::P0), plane_group(c1, step, F::P1));
            const typename F::Meta hdr = F::loadMeta(plane_group(cm, step / F::MetaGroups, F::MetaBytes));
            moe_stage_group<F, false>(packed, hdr, ushort(step % F::MetaGroups), table,
                                      my_stage + simd_lane * kMoeM64Stride);
          });
        }
        uint2 v[FM][2];
        load_inputs<FM>(x_half, K, step * kStep, l, v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (owns) {
          threadgroup const half *mine = my_stage + moe_m64_lane_offset(l);
          mma_group<FM, false>(v, [&](uint i, uint j) { return moe_m64_staged(mine, i, j); }, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    const MoeTileDescriptor dst = tiles[t];
    const float scale = owns ? moe_expert_scale(expert_scales, dst.expert, p.experts, up ? 1 : 0) : 0.0f;
    threadgroup bfloat *my_gate = gate + half_m * (32 * kColumns);
    if (!up && owns)
      elements(acc, l, [&](uint row, uint col, float v) { my_gate[row * kColumns + col] = bfloat(v * scale); });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up && owns) {
      const uint row_offset = half_m * 32;
      const uint live = dst.rows > row_offset ? min(dst.rows - row_offset, 32u) : 0u;
      moe_mma_store(acc, l, live, output + (ulong(dst.first_row + row_offset) * N + origin), N,
                    [&](float v, uint row, uint col) {
                      return product(v * scale, my_gate[l.fn * kColumns + l.fm + (row * kColumns + col)]);
                    });
    }
  });
}

MOE_MMA_COLD_HOT_GATE_UP("moe_expert_gguf_mma_m64", moe_expert_gguf_mma_m64_gate_up)
#undef MOE_MMA_COLD_HOT_GATE_UP

// A single input row is every expert's input. The gate and up simdgroups
// each cover 16 columns. Lanes 0-15 add each even group then their partner's
// odd group, keeping the unsplit column's order (ops/MoE.cpp pairedInput).
kernel void moe_expert_gguf_mma_m8_paired_gate_up(
    device bfloat *input [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]],
    device uchar *gsw1 [[buffer(4)]], device uchar *gsmeta [[buffer(5)]],
    device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
    device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]],
    device const uint *slots [[buffer(10)]],
    device const float *expert_scales [[buffer(11)]],
    constant MoeGgufGateUpParams &p [[buffer(12)]],
    constant ulong *chunks [[buffer(13)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment gs = moe_gguf_segment<1>(tile.expert, p.experts, p.input_size, p.output_size,
                                              p.gate_routed_format, p.gate_shared_format, slots, chunks,
                                              p.floor_slots, p.chunk_slots, 0, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us = moe_gguf_segment<1>(tile.expert, p.experts, p.input_size, p.output_size,
                                              p.up_routed_format, p.up_shared_format, slots, chunks,
                                              p.floor_slots, p.chunk_slots, 1, usw0, usw1, usmeta);
  const uint K = p.input_size, N = p.output_size;
  static_assert(MOE_MMA_SPLIT == 2 && kSplitWidth == 16);
  threadgroup half2 table[kQuantPairTableEntries];
  threadgroup bfloat gate[kSplitWidth];
  const bool up = simd_group == 1;
  const MoeGgufSegment s = up ? us : gs;
  const uint column = group.x * kSplitWidth + simd_lane % kSplitWidth;
  float total = 0;
  moe_mma_grid_column<8, 4>(s.format, [&](auto f) {
    using F = decltype(f);
    quant_pair_table<F>(table, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
    for (uint g = simd_lane / kSplitWidth; g < K / 32; g += 2) {
      float one[1];
      column_dot<F, 1>(input, 1, K, s.w0, s.w1, s.meta, column, g, g + 1, table, one);
      total += one[0];
      total += simd_shuffle_down(one[0], kSplitWidth);
    }
  });
  const bfloat value = bfloat(total * moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0));
  if (!up && simd_lane < kSplitWidth) gate[simd_lane] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (up && simd_lane < kSplitWidth)
    output[ulong(tile.first_row) * N + column] = bfloat(float(value) * splash_silu(float(gate[simd_lane])));
}
