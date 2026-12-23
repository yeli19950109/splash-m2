from pathlib import Path

s = Path("dev/benchmarks/decode_profile.mm").read_text()


def swap(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


marker = "      // Warm prefill and B1 decode with real work before measuring."
swap(marker, Path("../pair.inc").read_text() + marker)
swap(
    "using namespace splash;",
    """#include <bit>
#include <cstring>
#include <cmath>
#ifdef WITH_MIXER
#include "ops/AneMixer.hpp"
#endif
bool qTrial=false;
unsigned qFused=0, qPlain=0;
std::vector<uint32_t> *retained=nullptr;
using namespace splash;""",
)
swap(
    "    tokens += results[index].outputTokens.size();",
    """    if (retained) retained->insert(retained->end(), results[index].outputTokens.begin(), results[index].outputTokens.end());
    tokens += results[index].outputTokens.size();""",
)
swap(
    "      model::Runtime executor(context);",
    """#ifdef WITH_MIXER
      const auto layers=model::aneMixerLayers(model);
      ops::AneMixer mixer(backend,layers,false,256,[]{return false;});
      context.aneMixer=&mixer;
      std::cerr << "Gates only, " << mixer.layers() << " layers, " << mixer.allocatedBytes() << " bytes\\n";
#endif
      model::Runtime executor(context);""",
)
Path("build/pair.mm").write_text(s)
