from pathlib import Path
s=Path("dev/benchmarks/decode_profile.mm").read_text()
point="      // Warm prefill and B1 decode with real work before measuring."
assert s.count(point)==1
s=s.replace(point,r"""
      if (const auto *lengths = std::getenv("LENGTHS")) {
        std::istringstream seq(lengths);
        for (uint32_t n; seq >> n;) {
          if (!n || n > prompt.size()) throw std::invalid_argument("bad prefix length");
          auto gpuBefore = executor.telemetry().totalPrefillGpuSeconds;
          auto started = std::chrono::steady_clock::now();
          prefill(executor,lanes[0],std::span<const uint32_t>(prompt).first(n),answer);
          auto wall = std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
          auto gpu = executor.telemetry().totalPrefillGpuSeconds-gpuBefore;
          std::printf("RUN,%u,%.6f,%.6f,%d\n",n,1000.*gpu,1000.*wall,(int)NSProcessInfo.processInfo.thermalState);
          std::fflush(stdout);
          executor.end(lanes[0].id);
        }
        return 0;
      }
"""+point)
Path("build/prefill_bench.mm").write_text(s)
