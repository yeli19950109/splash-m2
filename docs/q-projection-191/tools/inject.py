from pathlib import Path

s = Path("runtime/ops/LinearGguf.cpp").read_text()
marker = "  requireSegments(packed, w.matrix);"
assert s.count(marker) == 1
s = s.replace(
    marker,
    """  if (!qTrial) {
    ++qPlain;
    return false;
  }
  ++qFused;
"""
    + marker,
)
Path("build/trial.cpp").write_text(
    "extern bool qTrial;\nextern unsigned qPlain, qFused;\n" + s
)
