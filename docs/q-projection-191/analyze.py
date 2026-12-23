"""Summarize paired Q projection checks. Input files contain one RUN line per cold prefill."""

import csv
from pathlib import Path
from statistics import median
import sys

out = Path(__file__).resolve().parent
raw = Path(sys.argv[1]) if len(sys.argv) > 1 else out / "results"
fields = "run warmup mode prompt prefill_ms gpu_ms old_layers merged_layers evaluations ane_ms logits first_id output_count decode_hash decode_ms thermal_before thermal_after".split()
cases = [(x, y) for x in ("m", "u", "a") for y in ("sc", "open")]
allrows = []
summary = []


def dump(name, rows):
    if not rows:
        return
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


runs = (
    [(v, m, "") for v, m in cases]
    + [(v, m, "-repeat") for v, m in cases]
    + [(v, m, "-log") for v, m in cases if v != "a"]
)
for var, model, extra in runs:
    file = raw / f"{var}-{model}{extra}.log"
    logs = extra == "-log"
    suite = extra[1:] if extra else "chat"
    if not file.exists():
        continue
    lines = [
        s.split(",")[1:] for s in file.read_text().splitlines() if s.startswith("RUN,")
    ]
    if len(lines) != (28 if logs else 62):
        print("Incomplete", file.name, len(lines))
        continue
    data = []
    for line in lines:
        row = dict(zip(fields, line, strict=True))
        row.update(variant=var, model=model, suite=suite)
        n = int(row["prompt"])
        expected = 10 * (n // 2048 + (n % 2048 >= 256))
        assert int(row["old_layers"]) == (expected if row["mode"] == "A" else 0)
        assert int(row["merged_layers"]) == (expected if row["mode"] == "B" else 0)
        assert int(row["evaluations"]) == (0 if var == "u" else expected * 4)
        assert row["thermal_before"] in ("0", "1", "2", "3") and row[
            "thermal_after"
        ] in ("0", "1", "2", "3")
        assert int(row["output_count"]) > 1
        allrows.append(row)
        if row["warmup"] == "0":
            data.append(row)
    for length in [512, 2048, 0] if logs else [256, 390, 509, 512, 1024, 2048, 4096, 0]:
        r = [x for x in data if not length or int(x["prompt"]) == length]
        if length:
            assert (
                len(
                    {
                        (
                            x["logits"],
                            x["first_id"],
                            x["output_count"],
                            x["decode_hash"],
                        )
                        for x in r
                    }
                )
                == 1
            )
            assert "".join(x["mode"] for x in r) == (
                ("BAABABBA" * 2 if length == 512 else "BAABBAAB")
                if logs
                else "ABBABAAB"
            )
        pairs = []
        for i in range(0, len(r), 2):
            a, b = sorted(r[i : i + 2], key=lambda p: p["mode"])
            assert a["prompt"] == b["prompt"] and a["mode"] != b["mode"]
            pairs.append((a, b))

        def cols(key):
            return [[float(pair[j][key]) for pair in pairs] for j in (0, 1)]

        at, bt = cols("prefill_ms")
        ag, bg = cols("gpu_ms")
        tokens = sum(int(a["prompt"]) for a, b in pairs)
        pct = lambda p, q: round(100 * (p / q - 1), 3)
        deltas = [100 * (a / b - 1) for a, b in zip(at, bt)]
        record = dict(
            variant=var,
            model=model,
            suite=suite,
            prompt=length or "all",
            pairs=len(pairs),
            faster=sum(x > 0 for x in deltas),
            a_ms=round(median(at), 3),
            b_ms=round(median(bt), 3),
            a_tps=round(tokens * 1000 / sum(at), 2),
            b_tps=round(tokens * 1000 / sum(bt), 2),
            throughput_pct=pct(sum(at), sum(bt)),
            paired_median_tps_pct=round(median(deltas), 3),
            wall_saved_ms_per_request=round((sum(at) - sum(bt)) / len(at), 3),
            gpu_saved_ms_per_request=round((sum(ag) - sum(bg)) / len(ag), 3),
            min_paired_pct=round(min(deltas), 3),
            max_paired_pct=round(max(deltas), 3),
            thermal_non_nominal=sum(
                x["thermal_before"] != "0" or x["thermal_after"] != "0" for x in r
            ),
        )
        summary.append(record)
        print(
            suite,
            var,
            model,
            str(length or "all").rjust(4),
            f"{record['a_tps']:7.1f} -> {record['b_tps']:7.1f}  {record['throughput_pct']:+6.2f}% median {record['paired_median_tps_pct']:+6.2f}%  win {record['faster']}/{len(pairs)} saved {record['wall_saved_ms_per_request']:6.2f} ms, GPU {record['gpu_saved_ms_per_request']:6.2f} ms  thermal {record['thermal_non_nominal']}",
        )
dump("samples.csv", allrows)
dump("summary.csv", summary)
print(len(allrows), "runs,", sum(r["warmup"] == "0" for r in allrows), "measured")
if len(allrows) == 856:
    for model in ("open", "sc"):
        for n in ("128", "256", "390", "509", "512", "1024", "2048", "4096"):
            for v in ("ma", "u"):
                a = [
                    r
                    for r in allrows
                    if r["model"] == model
                    and r["variant"] in v
                    and r["prompt"] == n
                    and r["suite"] != "log"
                ]
                assert (
                    len(
                        {
                            (
                                r["logits"],
                                r["first_id"],
                                r["output_count"],
                                r["decode_hash"],
                            )
                            for r in a
                        }
                    )
                    == 1
                )
    print("Checks across equivalent paths passed.")
    for k in ("chat", "repeat", "log"):
        group = [r for r in allrows if r["suite"] == k and r["warmup"] == "0"]
        print(
            k,
            "measurements",
            len(group),
            "ANE evaluations",
            sum(int(r["evaluations"]) for r in group),
            "thermal",
            {
                j: sum(
                    max(int(r["thermal_before"]), int(r["thermal_after"])) == j
                    for r in group
                )
                for j in range(4)
            },
        )
else:
    print("Partial result pending additional runs.")

combined = []
for suite, group in [
    ("chat", ("chat",)),
    ("repeat", ("repeat",)),
    ("log", ("log",)),
    ("both-chat", ("chat", "repeat")),
]:
    for v, model in cases[::2]:
        requests = [
            r
            for r in allrows
            if r["variant"] == v and r["suite"] in group and r["warmup"] == "0"
        ]
        if len(requests) != (48 if suite == "log" else 112 * len(group)):
            continue
        for count in [0] + sorted({int(r["prompt"]) for r in requests}):
            rows = [r for r in requests if not count or int(r["prompt"]) == count]
            a, b = [[r for r in rows if r["mode"] == side] for side in "AB"]
            assert len(a) == len(b)
            for x, y in zip(a, b):
                assert all(x[k] == y[k] for k in ("prompt", "suite", "model"))
            tokens = sum(int(x["prompt"]) for x in a)
            left, right = [[float(x["prefill_ms"]) for x in side] for side in [a, b]]
            change = [100 * (x / y - 1) for x, y in zip(left, right)]
            combined.append(
                dict(
                    variant=v,
                    suite=suite,
                    prompt=count or "all",
                    pairs=len(a),
                    faster=sum(x > 0 for x in change),
                    a_tps=round(1000 * tokens / sum(left), 3),
                    b_tps=round(1000 * tokens / sum(right), 3),
                    throughput_pct=round(100 * (sum(left) / sum(right) - 1), 4),
                    median_paired_pct=round(median(change), 4),
                    saved_ms_per_request=round((sum(left) - sum(right)) / len(a), 3),
                )
            )
dump("combined.csv", combined)
