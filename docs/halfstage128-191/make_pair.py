from pathlib import Path
s=Path('runtime/metal/kernels/shared/sparse_attention.metal').read_text()
part=(s[:s.index('// Sparse attention (')]+s[s.index("// A part's list"):s.index('// Split: group.x')]+s[s.index('// Apple7/8 register tile'):s.index('SGF_SPARSE_SPLITS(q8, _kv2_g12_vt')])
Path('build/pair.metal').write_text(part+'SGF_SPARSE_SPLITS(q8, _kv2_g8_vt_half128, 2, 8, int8_t)\n')
s=Path('runtime/ops/PagedAttention.cpp').read_text()
point='    const std::string splitPipeline = plan.splitPipeline(static_cast<bool>(blocks.locations));'
assert s.count(point)==1
s=s.replace(point,'''    std::string splitPipeline = plan.splitPipeline(static_cast<bool>(blocks.locations));
    if (splitPipeline == "attention_q8_sparse_sgf_kv2_g8_vt") {
      ++g8Calls;
      if (halfTrial) splitPipeline += "_half128";
    }''')
Path("build/pair.cpp").write_text('extern bool halfTrial;\nextern unsigned g8Calls;\n'+s)
s=Path("dev/benchmarks/decode_profile.mm").read_text()
point='      // Warm prefill and B1 decode with real work before measuring.'
assert s.count(point)==1
s=s.replace(point,r"""
      if (std::getenv("HALF_AB")) {
        std::vector<float> ref;
        std::vector<uint32_t> answerRef;
        for (char mode: std::string(std::getenv("HALF_AB"))) {
          halfTrial = mode=='B';
          lanes[0].finished=false;
          outputDigest=0xcbf29ce484222325ULL;
          g8Calls=0;
          const double before=executor.telemetry().totalPrefillGpuSeconds;
          const auto start=std::chrono::steady_clock::now();
          prefill(executor,lanes[0],prompt,answer);
          const auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
          double gpu=executor.telemetry().totalPrefillGpuSeconds-before;
          const unsigned preCalls=g8Calls;
          const auto logits=model::RuntimeInstrumentation::lastLogits(executor,0).first(descriptor.capabilities.vocabularySize);
          if (ref.empty()) ref.assign(logits.begin(), logits.end());
          if (std::memcmp(ref.data(),logits.data(),logits.size_bytes())) throw std::runtime_error("prefill logits differ");
          g8Calls=0;
          double dw=0, dg=0;
          uint64_t tokens=0;
          std::vector<uint32_t> current;
          retained=&current;
          for (unsigned i=0;i<cycles;++i) {
            if (lanes[0].finished) throw std::runtime_error("early end");
            auto t=decodeCycle(backend,executor,std::span<Lane>(&lanes[0],1));
            dw+=t.wallSeconds; dg+=t.gpuSeconds; tokens+=t.tokens;
          }
          retained=nullptr;
          if (answerRef.empty()) answerRef=current;
          if (current!=answerRef || current.size()!=tokens || !g8Calls || !preCalls) throw std::runtime_error("decode or path mismatch");
          std::printf("RUN,%c,%zu,%.6f,%.6f,%u,%u,%llu,%.6f,%.6f,%u,%016llx,%d\n",mode,prompt.size(),elapsed*1e3,gpu*1e3,preCalls,cycles,(unsigned long long)tokens,dw*1e3,dg*1e3,g8Calls,(unsigned long long)outputDigest,(int)NSProcessInfo.processInfo.thermalState);
          std::fflush(stdout);
          executor.end(lanes[0].id);
        }
        return 0;
      }
"""+point)
s=s.replace("using namespace splash;",'#include <cstring>\nbool halfTrial=false;\nunsigned g8Calls=0;\nstd::vector<uint32_t> *retained=nullptr;\nusing namespace splash;')
s=s.replace('    tokens += results[index].outputTokens.size();','    if (retained) retained->insert(retained->end(), results[index].outputTokens.begin(), results[index].outputTokens.end());\n    tokens += results[index].outputTokens.size();')
Path('build/pair.mm').write_text(s)
