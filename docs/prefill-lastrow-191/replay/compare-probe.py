"""From the experiment folder: src/.venv/bin/python compare-probe.py base A B > parity.csv."""
from pathlib import Path
from itertools import combinations
import sys
import csv
import numpy as np


def distribution(a, b):
    keep = np.isfinite(a)
    if (not keep.any() or not np.array_equal(keep, np.isfinite(b)) or
            not np.all(a[~keep] == -np.inf) or not np.all(b[~keep] == -np.inf)):
        raise ValueError("Invalid logits or different support")
    a, b = (r[keep].astype(np.float64) for r in (a, b))
    delta = np.abs(a - b)
    one, two = (r - r.max() for r in (a, b))
    one -= np.log(np.sum(np.exp(one)))
    two -= np.log(np.sum(np.exp(two)))
    # Sum p * (q/p - 1 - log(q/p)), algebraically KL(p || q);
    # expm1 avoids cancellation for near-identical distributions.
    ratio = two - one
    return delta.max(), delta.mean(), np.sum(np.exp(one) * (np.expm1(ratio) - ratio))


def load(root, case):
    f = root / case
    n = int(f.stem.split("-")[-1]) - 8
    h = np.fromfile(f.with_suffix(".hidden.bf16"), dtype="<u2")
    y = np.fromfile(f, dtype="<f4").reshape(9, -1)
    state = dict(line.split(" ", 1) for line in f.with_suffix(".state").read_text().splitlines())
    if set(state) != {"kv", "capture", "cell", "rings", "window"} or h.size != 2048:
        raise ValueError(f"Unexpected dimensions or state fields for {f}")
    return n, h, y, state


def row(left, right, case):
    n, h, a, s = load(left, case)
    _, k, b, t = load(right, case)
    h1, h2 = ((u.astype("<u4") << 16).view("<f4") for u in (h, k))
    if not np.isfinite(h1).all() or not np.isfinite(h2).all() or a.shape != b.shape:
        raise ValueError("Invalid hidden rows or vocabulary sizes")
    y0, y1 = (x.view("<u4") for x in (a, b))
    maxdiff, mae, kl = distribution(a[0], b[0])
    diffs = np.count_nonzero(y0[1:] != y1[1:])
    return dict(left=left, right=right, case=case.parent, n=n,
                states_differ="|".join(sorted(key for key in s if s[key] != t[key])),
                hidden_diff=np.count_nonzero(h != k), hidden_maxabs=np.max(np.abs(h1 - h2)),
                vocab=a.shape[1], logits_diff=np.count_nonzero(y0[0] != y1[0]),
                logits_maxabs=maxdiff, logits_mae=mae, kl=kl,
                top1_a=a[0].argmax(), top1_b=b[0].argmax(),
                decode_diff=diffs, decode_top1_diff=np.count_nonzero(a[1:].argmax(1) != b[1:].argmax(1)))


if __name__ == "__main__":
    roots = [Path(x) for x in sys.argv[1:]]
    if len(roots) < 2:
        raise SystemExit("Specify two or more folders containing MODEL-N/t-END.f32 dumps")
    cases = {f.relative_to(roots[0]) for f in roots[0].glob("*/t-*.f32") if not f.name.endswith(".captures.f32")}
    if not cases:
        raise SystemExit("No cases")
    out = None
    for left, right in combinations(roots, 2):
        for case in sorted(cases, key=lambda x: (str(x.parent), int(x.stem.split("-")[-1]))):
            scores = row(left, right, case)
            if out is None:
                out = csv.DictWriter(sys.stdout, fieldnames=list(scores), lineterminator="\n")
                out.writeheader()
            out.writerow(scores)
