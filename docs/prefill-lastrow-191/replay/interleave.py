from pathlib import Path
import subprocess
src=Path("runtime/model/Qwen4ExpTarget.cpp")
s=src.read_text()
base=subprocess.check_output(["git","show","8f16763dc3132197ef78996775fc096e8059a009:"+str(src)],text=True)
def sub(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
sub('namespace splash::model {','extern int experiment;\nnamespace splash::model {')
sub('  if (one && !step.spilled.active()) planOutputRows(step, index);',
    '  const bool fullMixer = experiment == 1 || step.spilled.active();\n  if (experiment && one && !fullMixer) planOutputRows(step, index);')
sub('if (one && step.spilled.active()) planOutputRows(step, index);','if (experiment && one && fullMixer) planOutputRows(step, index);')
sub('if (step.spilled.active()) {','if (fullMixer) {')
start=base.index('  const bool lastOnly = ')
end=base.index('\n}',start)
sub('  ops::MoE::addRouting(step.graph, step.ffn, layer.ffn, *step.moe);',base[start:end].replace('lastOnly = ', 'lastOnly = !experiment && '))
Path("build/comparison.cpp").write_text(s)
s=Path('build/prefill_bench.mm').read_text()
sub('using namespace splash;', 'int experiment;\nusing namespace splash;')
sub('for (uint32_t n; seq >> n;) {', 'for (uint32_t n; seq >> experiment >> n;) {')
sub('''          std::printf("RUN,%u,%.6f,%.6f,%d\\n",n,1000.*gpu,1000.*wall,(int)NSProcessInfo.processInfo.thermalState);''',r'''          const auto logits = model::RuntimeInstrumentation::lastLogits(executor, 0).first(descriptor.capabilities.vocabularySize);
          const auto top = std::max_element(logits.begin(), logits.end())-logits.begin();
          if (const char *output=std::getenv("DUMP")) {
            auto path = std::string(output)+"-"+std::to_string(experiment)+"-"+std::to_string(n)+".raw";
            std::ofstream f(path,std::ios::binary);
            f.write(reinterpret_cast<const char *>(logits.data()), logits.size_bytes());
            if (!f) throw std::runtime_error("logit dump failed");
          }
          std::printf("RUN,%d,%u,%.6f,%.6f,%d,%u\n",experiment,n,1000.*gpu,1000.*wall,(int)NSProcessInfo.processInfo.thermalState,(unsigned)top);''')
Path("build/paired.mm").write_text(s)
# Time the final Metal command buffer of each 40-layer prefill as a separate diagnostic.
s=Path('runtime/metal/MetalBackend.mm').read_text()
sub('            buffers.push_back(command.GPUEndTime - command.GPUStartTime);', '''            buffers.push_back(command.GPUEndTime - command.GPUStartTime);
            if (buffers.size() >= 40) {
                tailTime.fetch_add(static_cast<uint64_t>(buffers.back()*1.e9));
                tailCount.fetch_add(1);
            }''')
Path("build/metal-probe.mm").write_text('#include <atomic>\nstd::atomic<unsigned long long> tailTime{}, tailCount{};\n'+s)
s=Path("build/paired.mm").read_text()
sub('int experiment;', '#include <atomic>\nextern std::atomic<unsigned long long> tailTime, tailCount;\nint experiment;')
sub('          auto gpuBefore =', '          tailTime = tailCount = 0;\n          auto gpuBefore =')
sub('      // Streamed weights read on a pool of SSD readers, as the engine\'s do.', '      if (std::getenv("STAGED")) BackendInstrumentation::stageExpertTiles(backend);')
sub('%.6f,%d,%u\\n",experiment', '%.6f,%d,%u,%.6f,%llu\\n",experiment')
sub('thermalState,(unsigned)top);','thermalState,(unsigned)top,tailTime.load()*1.e-6,tailCount.load());')
Path("build/paired.mm").write_text(s)
