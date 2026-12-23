from pathlib import Path
for variant in ['base','split']:
 d=Path('build/pr149')/variant/'dev/benchmarks'
 s=(d/'decode_profile.mm').read_text()
 s=s.replace('    for (const uint32_t token : results[index].outputTokens)\n      for (const uint64_t word', '''    for (const uint32_t token : results[index].outputTokens)
      std::fprintf(stderr, "trace-token %u\\n", token);
    for (const uint32_t token : results[index].outputTokens)
      for (const uint64_t word''')
 s=s.replace('        outputDigest = 0xcbf29ce484222325ULL;', '''        std::fprintf(stderr, "begin-trace\\n");
        outputDigest = 0xcbf29ce484222325ULL;''')
 (d/'trace.mm').write_text(s)
