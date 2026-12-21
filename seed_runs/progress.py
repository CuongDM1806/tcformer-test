"""Progress of the seed runs: which (dataset, model, seed) still miss targets, as text bars.

python3 progress.py            -> print the progress block
build_table.py puts the same block at the top of SEED_RESULTS.md; add_run.py prints it after each import.
Expected set: every model seen on any dataset x seeds 0,1,2 x all targets of the dataset.
A seed recovered from the paper (source paper / paper-mean) counts as done, marked (p).
"""
import csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
N_TARGETS = {"bcic2a": 9, "bcic2b": 9, "zhou2016": 4, "openbmi": 54}
SEEDS = ("0", "1", "2")
W = 10  # bar width


def bar(k, n, w=W):
    f = round(w * k / n) if n else 0
    if 0 < k < n:
        f = min(max(f, 1), w - 1)  # partial never looks empty or full
    return "█" * f + "░" * (w - f)


def progress_lines():
    rows = list(csv.DictReader(open(HERE / "per_subject.csv")))
    models = sorted({r["model"] for r in rows})
    subs = defaultdict(set)
    paper = set()
    for r in rows:
        key = (r["dataset"], r["model"], r["seed"])
        if r["source"] != "run":
            paper.add(key)
        if int(float(r["subject_id"])) > 0:
            subs[key].add(int(float(r["subject_id"])))

    def count(ds, m, s):
        n = N_TARGETS[ds]
        if (ds, m, s) in paper:
            return n
        return len(subs[(ds, m, s)] & set(range(1, n + 1)))

    out = []
    width = max(map(len, models))
    for ds, n in N_TARGETS.items():
        cells = {(m, s): count(ds, m, s) for m in models for s in SEEDS}
        done = sum(cells.values())
        total = n * len(models) * len(SEEDS)
        full_seeds = sum(v == n for v in cells.values())
        out.append(f"{ds:<9} {bar(done, total, 20)} {100 * done / total:5.1f}%  "
                   f"({full_seeds}/{len(cells)} model×seed đủ)")
        for m in models:
            if all(cells[(m, s)] == n for s in SEEDS):
                continue
            parts = []
            for s in SEEDS:
                k = cells[(m, s)]
                miss = sorted(set(range(1, n + 1)) - subs[(ds, m, s)]) if k < n else []
                if k == 0:
                    tail = "chưa chạy"
                elif k == n:
                    tail = "đủ" + (" (p)" if (ds, m, s) in paper else "")
                else:
                    tail = f"thiếu {rng(miss)}"
                parts.append(f"s{s} {bar(k, n)} {k:>2}/{n} {tail:<14}")
            out.append(f"  {m:<{width}}  " + "  ".join(parts).rstrip())
    return out


def rng(xs):
    """[1,2,3,7,8] -> 'S1-3,7-8'"""
    spans, start = [], xs[0]
    for a, b in zip(xs, xs[1:] + [None]):
        if b != a + 1:
            spans.append(f"{start}" if start == a else f"{start}-{a}")
            start = b
    return "S" + ",".join(spans)


if __name__ == "__main__":
    print("\n".join(progress_lines()))
