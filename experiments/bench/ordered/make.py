from pathlib import Path
import sys
d=Path(__file__).resolve().parent
v=sys.argv[1]
lanes=int(sys.argv[2])
f='runtime/ops/LinearGguf.cpp'
s=(d/'base'/f).read_text()
a=s.index('    if (w.epilogue == LinearEpilogue::Residual)', s.index('void Linear::addGgufColumn'))
s=s[:a]+'''    // Divide every original K interval evenly so each simdgroup executes
    // the shuffles with all lanes active, including on the last iteration.
    constexpr uint32_t lanes = LANES, columns = GGUF_COLUMN_COLUMNS / lanes;
    if (mma() && splits == 1 && w.epilogue == LinearEpilogue::HyperLow &&
        w.matrix.inputSize % (32 * GGUF_COLUMN_SPLITS * lanes) == 0 &&
        s.outputSize / GGUF_COLUMN_COLUMNS < calibration_.cores) {
      graph.add("gguf_column_l_ordered", {b.input, s.plane0, s.plane1Slot(), s.meta, b.output},
                GgufColumnParams{w.rows, w.matrix.inputSize, w.matrix.outputSize, s.columnOffset, s.formatId, 1},
                {s.outputSize / columns, 1, 1}, {GGUF_COLUMN_THREADS, 1, 1});
      specializeFormats(graph, std::array{&s});
      continue;
    }
'''.replace('LANES',str(lanes))+s[a:]
(d/v/f).write_text(s)
(d/v/'runtime/metal/kernels/decode/linear_gguf_ordered.metal').write_text((d/'ordered.metal').read_text().replace('Lanes = 8,','Lanes = '+str(lanes)+','))
