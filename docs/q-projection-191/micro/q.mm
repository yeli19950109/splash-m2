#include "tests/engine/MoeFixture.hpp"
#include "metal/CommandGraph.hpp"
#include <random>
#include <iostream>
#include <cstdio>
#include <cstring>
using namespace splash;
using namespace gguf_reference;

int main(int argc, char** argv) {
  if(argc!=2) return 1;
  metal::MetalBackend backend(argv[1]);
  std::mt19937 rng(17);
  constexpr uint32_t K = 2048, packed = 9216, heads = 16, hd = 256, n = 2 * heads * hd, L = 10;
  for (auto f: {Q80,Q4K}) {
    auto native=makeNative(f,n,K,rng);
    auto planes=repack(f,native,n,K,nullptr);
    std::vector<ops::QuantizedSegment> weights;
    for(uint32_t i=0;i<L;++i) weights.push_back(moe_fixture::planeSegment(backend,f,planes,n,K));
    auto input=moe_fixture::bfloatBuffer(backend,moe_fixture::activations(2048*K,rng),"input");
    for (uint32_t rows: {256u,390u,509u,512u,1024u,2048u,512u}) {
      metal::CommandGraph graph[2];
      metal::MetalBuffer out[2];
      for(int variant=0;variant<2;variant++) {
        out[variant]=moe_fixture::zeros(backend,size_t(rows)*packed*2,"out");
        std::memset(out[variant].contents(),0x55,out[variant].sizeBytes());
        for(auto &s:weights) {
          auto slice=[&](const metal::MetalBuffer &b,uint32_t column) {
            return backend.view(b,uint64_t{column}*(b.sizeBytes()/n),hd*(b.sizeBytes()/n));
          };
          if(variant==0) {
            for(uint32_t h=0;h<heads;++h) {
              const auto offset=h*2*hd;
              auto meta=slice(s.meta,offset);
              graph[variant].add(std::string("gguf_prefill_mma_")+s.name()+"_a",
                   {input,slice(s.plane0,offset),meta,meta,out[variant]},
                   GgufPrefillMmaParams{K,rows,packed,offset},{(rows+63)/64,4,1},{128,1,1});
            }
          } else {
              graph[variant].add(std::string("trial_prefill_mma_")+s.name()+"_a",
                    {input,s.plane0,s.plane1Slot(),s.meta,out[variant]},
                    GgufPrefillMmaParams{K,rows,packed,0},{(rows+63)/64,64,1},{128,1,1});
          }
        }
      }
      auto run=[&](int v){return backend.submitCommandAsync(graph[v].dispatches()).wait().gpuSeconds*1000/L;};
      for (int i=0;i<4;++i) {run(0);run(1);}
      if(std::memcmp(out[0].contents(),out[1].contents(),out[0].sizeBytes())) throw std::runtime_error("output differs");
      size_t changed=0;
      const auto data=static_cast<const uint16_t*>(out[1].contents());
      for(uint32_t i=0;i<rows;++i)for(uint32_t c=0;c<packed;++c){
        if(data[i*packed+c]==0x5555) continue;
        if(c>=n || (c/hd)%2) throw std::runtime_error("gate or KV overwritten");
        ++changed;
      }
      if(changed<size_t(rows)*hd*heads/2) throw std::runtime_error("too few columns");
      std::array<std::vector<double>,2> samples;
      for(int r=0;r<8;r++)for(int v:{0,1,1,0}) samples[v].push_back(run(v));
      for(auto &a:samples)std::sort(a.begin(),a.end());
      const auto med=[&](int i){return (samples[i][7]+samples[i][8])/2;};
      printf("%s rows=%4u baseline=%.5f ms merged=%.5f ms change=%+.2f%% ten_layer_delta=%.4f ms equal=yes\n",
             fmtName(f),rows,med(0),med(1),100*(med(1)/med(0)-1), L*(med(1)-med(0)));
      fflush(stdout);
    }
  }
}
