// Reuse the upstream GPU fixtures and reference assertions for G8 INT8 only.
#define main full_attention_suite
#include "focused-fixture.inc"
#undef main

int main(int argc, char **argv) {
  try {
    require(argc == 2, "expected metallib");
    metal::MetalBackend backend(argv[1]);
    require(backend.capabilities().appleGpuFamily < 9, "expected Apple7/8");
    gTile = ops::AttentionTile::Register;
    for (const auto &geometry : kGeometries) {
      if (sectionOf(geometry, kv::Format::Int8) != "16x2-sparse-int8") continue;
      auto layout = geometry.layout(kv::Format::Int8);
      constexpr uint32_t heads = 16;
      checkPrefill(backend, heads, layout, 33, 7);
      checkPrefill(backend, heads, layout, 1023, 8);
      checkPrefill(backend, heads, layout, 6145, 77);
      const std::array lane{Lane{77, 6145, 0}};
      auto data = makeCase(backend, heads, layout, lane);
      setQsaMasks(data);
      checkReference(data, run(backend, data));
      checkLastTiles(backend, heads, layout, lane, true);
      checkPackedGate(backend, heads, layout, ops::StepKind::Decode);
      checkLateRows(backend, heads, layout);
      auto laneData = makeCase(backend, heads, layout, lanesOf(3, kLaneRows, 1023));
      setQsaMasks(laneData);
      checkReference(laneData, run(backend, laneData));
      checkLanes(backend, heads, layout, 1023, 3);
      checkLocations(backend, heads, layout);
      for (const auto [history, rows] : std::array<std::array<uint32_t, 2>, 2>{{{6145, 77}, {4096, 130}}}) {
        checkStagedPrefill(backend, heads, layout, history, rows, false);
        checkStagedPrefill(backend, heads, layout, history, rows, true);
      }
      std::cout << "G8 INT8 reference subset PASS\n";
      return 0;
    }
    throw std::runtime_error("G8 not found");
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
