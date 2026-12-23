"""Create two fixed log prompts from the repo's serving workload."""

import sys
from pathlib import Path
from tokenizers import Tokenizer
from dev.benchmarks.serving.clients import serve1_messages

root = Path(sys.argv[1])
tokenizer = Tokenizer.from_file(str(Path(sys.argv[2]) / "tokenizer/tokenizer.json"))
text = serve1_messages(4096, 1)[0]["content"]
head, tail = text.split("Ignore the log.")
encode = lambda s: tokenizer.encode(s, add_special_tokens=False).ids
header = encode("<|im_start|>user\n")
suffix = encode(
    "\nIgnore the log."
    + tail
    + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)
body = encode(head)
for length in (512, 2048):
    ids = header + body[: length - len(header) - len(suffix)] + suffix
    assert len(ids) == length
    (root / f"log-{length}.ids").write_text(" ".join(map(str, ids)) + "\n")
    print(length, tokenizer.decode(ids[-45:]))
