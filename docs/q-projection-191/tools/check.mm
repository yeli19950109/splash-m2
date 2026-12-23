// Run with a metallib containing both the original and merged Q projection kernels.
// The baseline consists of the separate Q segments used by the gates-only mixer.
#include "tests/engine/MoeFixture.hpp"
#include "metal/CommandGraph.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace splash;
using namespace gguf_reference;
constexpr uint32_t kInput = 2048, kHeads = 16, kWidth = 256, kWeights = 2 * kHeads * kWidth;
constexpr uint32_t kStride = 9216, kMaxRows = 2048;
constexpr std::array<uint32_t, 21> kCases{
    1, 31, 32, 33, 63, 64, 65, 128, 255, 256, 257, 287, 288, 289, 390, 509, 512, 513, 1024, 2047, 2048};
static_assert(kWidth == 4 * GGUF_TILE_COLUMNS);

void checkFormat(metal::MetalBackend &backend, Fmt format, std::mt19937 &rng) {
  auto s = [&] {
    const auto native = makeNative(format, kWeights, kInput, rng);
    return moe_fixture::planeSegment(backend, format, repack(format, native, kWeights, kInput, nullptr),
                                     kWeights, kInput);
  }();
  if (s.plane1) throw std::runtime_error("expected one code plane");
  const auto input = moe_fixture::bfloatBuffer(backend, moe_fixture::activations(kMaxRows * kInput, rng), "input");
  const std::string name = std::string("gguf_prefill_mma_") + s.name() + "_a";
  constexpr uint16_t sentinel[2] = {0x7fc5, 0xffc6};
  metal::MetalBuffer out[2];
  for (auto &buffer : out)
    buffer = moe_fixture::zeros(backend, uint64_t{kMaxRows + 64} * kStride * sizeof(uint16_t), "packed");
  const auto slice = [&](const metal::MetalBuffer &plane, uint32_t offset) {
    const uint64_t bytes = plane.sizeBytes() / kWeights;
    return backend.view(plane, offset * bytes, kWidth * bytes);
  };
  for (const uint32_t rows : kCases) {
    const uint32_t rowTiles = (rows + 63) / 64;
    const auto words = uint64_t{rows + 64} * kStride;
    for (int v = 0; v < 2; ++v)
      std::fill_n(static_cast<uint16_t *>(out[v].contents()), words, sentinel[v]);

    metal::CommandGraph graph;
    for (uint32_t head = 0; head < kHeads; ++head) {
      const uint32_t offset = head * 2 * kWidth;
      const auto meta = slice(s.meta, offset);
      graph.add(name, {input, slice(s.plane0, offset), meta, meta, out[0]},
                GgufPrefillMmaParams{kInput, rows, kStride, offset}, {rowTiles, 4, 1}, {128, 1, 1});
    }
    graph.add(name + "_query_heads", {input, s.plane0, s.plane1Slot(), s.meta, out[1]},
              GgufPrefillMmaParams{kInput, rows, kStride, 0}, {rowTiles, 64, 1}, {128, 1, 1});
    (void)backend.submitCommandAsync(graph.dispatches()).wait();

    const auto *a = static_cast<const uint16_t *>(out[0].contents());
    const auto *b = static_cast<const uint16_t *>(out[1].contents());
    uint64_t nonzero = 0;
    for (uint32_t r = 0; r < rows + 64; ++r) {
      for (uint32_t c = 0; c < kStride; ++c) {
        const uint32_t idx = r * kStride + c;
        const bool q = r < rows && c < kWeights && (c / kWidth) % 2 == 0;
        if (q ? (a[idx] != b[idx] || (a[idx] & 0x7f80u) == 0x7f80u)
              : (a[idx] != sentinel[0] || b[idx] != sentinel[1])) {
          std::fprintf(stderr, "FAIL %s rows=%u r=%u c=%u region=%s baseline=0x%04x candidate=0x%04x\n",
                       s.name(), rows, r, c, q ? "Q" : r >= rows ? "guard" : c >= kWeights ? "KV" : "gate",
                       unsigned(a[idx]), unsigned(b[idx]));
          throw std::runtime_error("different Q, non-finite Q or untouched-region mismatch");
        }
        nonzero += q && (a[idx] & 0x7fffu);
      }
    }
    if (!nonzero) throw std::runtime_error("all Q outputs were zero");
    std::printf("PASS %s rows=%u Q_words=%u nonzero=%llu gate/KV/64_guard_rows=unchanged\n",
                s.name(), rows, rows * kWidth * kHeads, static_cast<unsigned long long>(nonzero));
  }
}
}  // namespace

int main(int argc, const char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: check METALLIB\n");
    return 64;
  }
  try {
    metal::MetalBackend backend(argv[1]);
    std::mt19937 rng(17);
    for (auto f : {Q80, Q4K}) checkFormat(backend, f, rng);
    std::printf("PASS %zu cases on %s\n", 2 * kCases.size(), backend.capabilities().deviceName.c_str());
    return 0;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "Q projection check: %s\n", ex.what());
    return 1;
  }
}
