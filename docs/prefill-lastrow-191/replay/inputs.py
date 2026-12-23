"""Rebuild the synthetic benchmark prompts using the upstream serving fixture."""
import array
import hashlib
import os
from pathlib import Path
import sys

from tokenizers import Tokenizer

sys.path.insert(0, str(Path("src").resolve()))
from dev.benchmarks.serving.clients import serve1_messages

expected = (
    "f235f0731db9dfad6b65910dce5423ee6b7a397ca557d2f5569728c14f2505a9",
    "f30a161eb6b48ff0363cf9f265937354da1eaf5effdab2cf711658a86900f4d5",
)
tokenizer = Tokenizer.from_file(os.environ["SC"] + "/tokenizer/tokenizer.json")
for sample, digest in enumerate(expected, 1):
    text = serve1_messages(23000, sample)[-1]["content"]
    ids = [248045, 846, 198] + tokenizer.encode(text, add_special_tokens=False).ids
    data = array.array("I", ids).tobytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Input {sample} differs from the original experiment")
    Path(f"tokens{sample}.bin").write_bytes(data)
    Path(f"tokens{sample}.txt").write_text(" ".join(map(str, ids[:16384])))
