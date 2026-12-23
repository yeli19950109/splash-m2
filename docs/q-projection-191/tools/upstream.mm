// Compare both paths through the trial's actual prefill dispatch code.
#include "tests/engine/MoeFixture.hpp"
#include "metal/CommandGraph.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>

bool qTrial = false;
unsigned qFused = 0, qPlain = 0;

namespace {
using namespace splash;
using namespace gguf_reference;
constexpr uint32_t kInput = 2048, kQ = 8192, kKV = 512, kStride = kQ + 2 * kKV, kMaxRows = 2048;
constexpr std::array<uint32_t, 20> kCases{
    129, 159, 160, 161, 191, 192, 193, 255, 256, 257, 287, 288, 289, 390, 509, 512, 513, 1024, 2047, 2048};

void check(metal::MetalBackend &backend, Fmt qk, Fmt v, std::mt19937 &rng) {
  const auto segment = [&](Fmt format, uint32_t width, uint32_t offset) {
    const auto native = makeNative(format, width, kInput, rng);
    auto s = moe_fixture::planeSegment(backend, format, repack(format, native, width, kInput, nullptr), width, kInput);
    s.columnOffset = offset;
    return s;
  };
  const ops::Projection projection(kStride, kInput, {{segment(qk, kQ, 0),
                                                      segment(qk, kKV, kQ),
                                                      segment(v, kKV, kQ + kKV)}});
  const ops::Linear linear(backend.capabilities(), ops::Int8Activations::Off, ops::StepKind::Prefill);
  const auto input = moe_fixture::bfloatBuffer(backend, moe_fixture::activations(kMaxRows * kInput, rng), "input");
  const std::string label = std::string(fmtName(qk)) + "/" + fmtName(qk) + "/" + fmtName(v);
  const auto plain = [](Fmt f) { return std::string("gguf_prefill_mma_") + fmtName(f) + "_a"; };
  constexpr uint16_t poison[2] = {0x7fc5, 0xffc6};
  metal::MetalBuffer out[2];
  for (auto &buffer : out)
    buffer = moe_fixture::zeros(backend, uint64_t{kMaxRows + 64} * kStride * sizeof(uint16_t), "packed");
  for (const uint32_t rows : kCases) {
    const uint64_t words = uint64_t{rows + 64} * kStride;
    for (int i = 0; i < 2; ++i)
      std::fill_n(static_cast<uint16_t *>(out[i].contents()), words, poison[i]);

    metal::CommandGraph graph;
    qTrial = false;
    linear.addProjection(graph, input, projection, out[0], rows);
    auto ds = graph.dispatches();
    if (ds.size() != 3 || ds[0].pipelineName != plain(qk) || ds[1].pipelineName != plain(qk) ||
        ds[2].pipelineName != plain(v))
      throw std::runtime_error("unexpected baseline dispatches at " + label + " rows=" + std::to_string(rows));
    qTrial = true;
    linear.addProjection(graph, input, projection, out[1], rows);
    ds = graph.dispatches();
    const unsigned merged = qk == v ? 1u : 2u;
    if (ds.size() != 3 + merged || ds[3].pipelineName != std::string("gguf_prefill_mma_qkv_") + fmtName(qk) ||
        (qk != v && ds[4].pipelineName != plain(v)))
      throw std::runtime_error("unexpected candidate dispatches at " + label + " rows=" + std::to_string(rows));
    (void)backend.submitCommandAsync(ds).wait();

    const auto *a = static_cast<const uint16_t *>(out[0].contents());
    const auto *b = static_cast<const uint16_t *>(out[1].contents());
    std::array<uint64_t, 3> nonzero{};
    for (uint32_t r = 0; r < rows + 64; ++r) {
      for (uint32_t c = 0; c < kStride; ++c) {
        const uint32_t idx = r * kStride + c;
        if (r < rows ? (a[idx] != b[idx] || (a[idx] & 0x7f80u) == 0x7f80u)
                     : (a[idx] != poison[0] || b[idx] != poison[1])) {
          std::fprintf(stderr, "FAIL %s rows=%u r=%u c=%u region=%s baseline=0x%04x candidate=0x%04x\n",
                       label.c_str(), rows, r, c,
                       r >= rows ? "guard" : c < kQ ? "Q/gate" : c < kQ + kKV ? "K" : "V",
                       unsigned(a[idx]), unsigned(b[idx]));
          throw std::runtime_error("QKV mismatch, non-finite or guard corrupted");
        }
        if (r < rows && (a[idx] & 0x7fffu)) ++nonzero[c < kQ ? 0 : c < kQ + kKV ? 1 : 2];
      }
    }
    if (std::ranges::find(nonzero, 0u) != nonzero.end()) throw std::runtime_error("empty projection");
    std::printf("PASS %s rows=%u dispatches=3->%u equal_BF16_words=%u guard_rows=64\n",
                label.c_str(), rows, merged, rows * kStride);
  }
}
}  // namespace

int main(int argc, const char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: upstream METALLIB\n");
    return 64;
  }
  try {
    metal::MetalBackend backend(argv[1]);
    std::mt19937 rng(17);
    check(backend, Q80, Q80, rng);
    check(backend, Q4K, Q4K, rng);
    check(backend, Q4K, Q6K, rng);
    if (qPlain != 3 * kCases.size() || qFused != qPlain) throw std::runtime_error("unexpected trial counters");
    std::printf("PASS %u cases on %s\n", qFused, backend.capabilities().deviceName.c_str());
    return 0;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "QKV projection check: %s\n", ex.what());
    return 1;
  }
}
