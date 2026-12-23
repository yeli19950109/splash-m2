"""Recompute archived figures without Metal, checkpoints or third-party packages."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from math import isclose

folder = Path(__file__).resolve().parent
with (folder / "samples.csv").open() as f:
    samples = list(csv.DictReader(f))
assert Counter(r["model"] for r in samples) == {"SC": 66, "OU": 26}
groups = defaultdict(list)
for r in samples:
    groups[r["model"], r["group"]].append(r)
    assert (int(r["tokens"]) + 2047) // 2048 == int(r["chunks"])
for rows in groups.values():
    assert all(int(r["complete_triplet"]) == (len(rows) == 3) for r in rows)
    assert len({r["tokens"] for r in rows}) == 1
    if len(rows) == 3:
        assert {r["variant"] for r in rows} == {"base", "hc", "both"}
selected = [r for r in samples if r["model"] == "SC" and r["warmup"] == "0" and r["complete_triplet"] == "1"]
rates = []
for v in ("base", "hc", "both"):
    rows = [r for r in selected if r["variant"] == v]
    tokens = sum(int(r["tokens"]) for r in rows)
    assert len(rows) == 21 and tokens == 64512
    rate = tokens * 1000 / sum(float(r["wall_ms"]) for r in rows)
    rates.append(rate)
    print(f"SC117 {v} {rate:.1f} tok/s, {rate/rates[0]-1:+.2%} vs base")
print(f"Step 2 vs step 1 {rates[2]/rates[1]-1:+.2%}")
with (folder / "parity.csv").open() as f:
    parity = list(csv.DictReader(f))
assert len(parity) == 75
for pair, expected in [(("base", "hc"), 12), (("base", "both"), 12), (("hc", "both"), 0)]:
    rows = [r for r in parity if (r["left"], r["right"]) == pair]
    assert len(rows) == len({(r["case"], r["n"]) for r in rows}) == 25
    assert all(r["vocab"] == "248320" and not r["states_differ"] and r["top1_a"] == r["top1_b"]
               and int(r["decode_diff"]) == 0 for r in rows)
    assert sum(int(r["hidden_diff"]) > 0 for r in rows) == expected
    assert sum(int(r["logits_diff"]) > 0 for r in rows) == expected
    peak = max(float(r["logits_maxabs"]) for r in rows)
    assert isclose(peak, 0.019518136978149414 if expected else 0.0)
    print(*pair, f"{expected}/25 changed, max absolute logit difference {peak:.8g}")
