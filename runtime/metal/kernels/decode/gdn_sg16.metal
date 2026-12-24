// The GDN decode kernels of sixteen simdgroups a threadgroup (_sg16,
// GDN::decodeSimdgroups), gdn.metal's of eight: a library module of their
// own, so that gdn.metal's kernels, and the helpers they leave for the other
// modules' (gguf_sg::write_input), compile as they do without them.
#include "metal/kernels/common/gdn_decode.h"

#define GDN_DECODE_SG16_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, W, State, \
                               Simdgroups) \
  [[max_total_threads_per_threadgroup(32 * Simdgroups)]] \
  GDN_DECODE_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, W, State, Simdgroups)
#define GDN_DECODE_SG16_TABLE_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, Layout, W, \
                                     State, Simdgroups) \
  [[max_total_threads_per_threadgroup(32 * Simdgroups)]] \
  GDN_DECODE_TABLE_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, Layout, W, State, \
                          Simdgroups)

#define GDN_DECODE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, W) \
  GDN_DECODE_STATES(GDN_DECODE_SG16_KERNEL, Name##_sg16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, 16, W)
#define GDN_DECODE_TABLE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Layout, W) \
  GDN_DECODE_STATES(GDN_DECODE_SG16_TABLE_KERNEL, Name##_sg16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, \
                    16, Layout, W)
GDN_DECODE_SHAPES(GDN_DECODE_ENTRY, GDN_DECODE_TABLE_ENTRY)

// Table16F: the fp32 table of Apple7/8's register tile, whose GDN takes sixteen
// simdgroups where each value head has a core of its own (ops::kApple7Gdn).
#define GDN_DECODE_TABLE16F_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, W) \
  GDN_DECODE_STATES(GDN_DECODE_SG16_TABLE_KERNEL, Name##_sg16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, \
                    16, gguf_sg::Table16F, W)
GDN_DECODE_TABLE16F_ENTRY(verify_gdn_fused_table16f, 16, 48, 128, 10240, 16640, bfloat)
GDN_DECODE_TABLE16F_ENTRY(verify_gdn_fused_table16f_vh32, 16, 32, 128, 8192, 12544, bfloat)
GDN_DECODE_TABLE16F_ENTRY(verify_gdn_fused_table16f_f32, 16, 48, 128, 10240, 16640, float)
GDN_DECODE_TABLE16F_ENTRY(verify_gdn_fused_table16f_vh32_f32, 16, 32, 128, 8192, 12544, float)
GDN_DECODE_TABLE16F_ENTRY(verify_gdn_fused_table16f_vh64, 16, 64, 128, 12288, 20736, bfloat)
GDN_DECODE_TABLE16F_ENTRY(verify_gdn_fused_table16f_vh64_f32, 16, 64, 128, 12288, 20736, float)
GDN_DECODE_TABLE16F_ENTRY(verify_gdn_fused_table16f_p16512_f32, 16, 48, 128, 10240, 16512, float)
#undef GDN_DECODE_TABLE16F_ENTRY
#undef GDN_DECODE_SG16_TABLE_KERNEL
#undef GDN_DECODE_SG16_KERNEL

#undef GDN_DECODE_ENTRY
#undef GDN_DECODE_TABLE_ENTRY
#undef GDN_DECODE_SHAPES
#undef GDN_DECODE_STATES
#undef GDN_DECODE_KERNEL
#undef GDN_DECODE_TABLE_KERNEL
#undef GDN_DECODE_BODY
#undef GDN_DECODE_THREADS
#undef GDN_DECODE_BUFFERS
