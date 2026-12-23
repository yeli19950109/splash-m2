from pathlib import Path
p=Path('build/pr149/finalmoe/dev/tests/engine/gguf_moe_test.mm')
s=p.read_text()
start=s.index('  // A model\'s prefill on the staged 32-row tiles',s.index('int moe(MetalBackend'))
end=s.index('  // Exercise the direct single-row pass',start)
s=s[:start]+'  if (std::getenv("SPLASH_ONLY_PAIRED") == nullptr) {\n'+s[start:end]+'  }\n'+s[end:]
s=s.replace('      if (chained || argc == 2) partialExpertInput(backend);','      if (std::getenv("SPLASH_ONLY_PAIRED")) return moe(backend) ? 1 : 0;\n      if (chained || argc == 2) partialExpertInput(backend);')
s=s.replace('  // A down projection of the formats whose superblocks','  if (std::getenv("SPLASH_ONLY_PAIRED")) return failures;\n  // A down projection of the formats whose superblocks')
(p.parent/'paired_check.mm').write_text(s)
