"""Build SEED_RESULTS.md from per_subject.csv (append new runs to the CSV, then rerun)."""
import csv, statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
rows = list(csv.DictReader(open(HERE / "per_subject.csv")))
META = {"model", "dataset", "seed", "subject_id", "source", "latency_source"}
ALL_M = [c for c in rows[0].keys() if c not in META]
PCT = {c for c in ALL_M if c.endswith("_acc")}

def fmt(v, m):
    return f"{100*v:.2f}" if m in PCT else (f"{v:.3f}" if "kappa" in m else f"{v:.2f}")

def sd(xs):  # across subjects: population std (ddof=0), same as the run's summary log
    return st.pstdev(xs)

def sd_seed(xs):  # across seeds: sample std (ddof=1)
    return st.stdev(xs) if len(xs) > 1 else 0.0

# Trainable parameters, from the "Trainable parameters:" line of each run log.
PARAMS = {"ssm_dan-tr-offline_online": 160822, "atcnet": 113732, "eegconformer": 789572, "ttime": 9520, "rmetnet": 193783,
          "satransnet": 155636, "tcformer": 127212, "ssm_dan-source_only": 98416,
          "ssm_dan-no_da": 131890, "ssm_dan-no_ra-no_da": 131890, "ssm_dan-per_session_ra": 132022, "ssm_dan": 132022, "ssm_dan-no_ra": 132022, "bft": 40593, "eegencoder": 197172}
# Per-dataset counts where the input shape changes them (dataset, model) -> count.
PARAMS_DS = {("zhou2016", "ssm_dan-tr-offline_online"): 159218, ("bcic2b", "ssm_dan-tr-offline_online"): 157038, ("bcic2b", "ssm_dan-no_ra-no_da"): 128106, ("bcic2b", "ssm_dan-no_da"): 128106, ("bcic2b", "ssm_dan-no_ra"): 128238, ("bcic2b", "tcformer"): 123428, ("bcic2b", "eegencoder"): 196234, ("bcic2b", "ttime"): 6270, ("bcic2b", "bft"): 39943, ("bcic2b", "ssm_dan-source_only"): 94632, ("bcic2b", "ssm_dan"): 128238, ("bcic2b", "rmetnet"): 159141, ("bcic2b", "satransnet"): 153674, ("bcic2b", "ssm_dan-per_session_ra"): 128238, ("bcic2b", "eegconformer"): 759106, ("bcic2b", "atcnet"): 112794, ("zhou2016", "ssm_dan-per_session_ra"): 130418, ("zhou2016", "ssm_dan-no_ra"): 130418, ("zhou2016", "bft"): 50968, ("zhou2016", "ssm_dan-no_ra-no_da"): 130286, ("zhou2016", "ssm_dan-no_da"): 130286, ("zhou2016", "rmetnet"): 306638, ("zhou2016", "satransnet"): 154955, ("zhou2016", "tcformer"): 125608, ("zhou2016", "ttime"): 8435, ("zhou2016", "eegconformer"): 858659, ("zhou2016", "eegencoder"): 196751, ("zhou2016", "atcnet"): 113311, ("zhou2016", "ssm_dan"): 130418, ("zhou2016", "ssm_dan-source_only"): 96812, ("openbmi", "ssm_dan-no_da"): 139434, ("openbmi", "rmetnet"): 3069285, ("openbmi", "bft"): 6979, ("openbmi", "satransnet"): 155314, ("openbmi", "atcnet"): 114682, ("openbmi", "tcformer"): 134756, ("openbmi", "ttime"): 5610, ("openbmi", "eegencoder"): 198122, ("openbmi", "eegconformer"): 443906, ("openbmi", "ssm_dan-no_ra-no_da"): 139434, ("openbmi", "ssm_dan"): 139566, ("openbmi", "ssm_dan-no_ra"): 139566, ("openbmi", "ssm_dan-per_session_ra"): 139566, ("openbmi", "ssm_dan-source_only"): 105960, ("openbmi", "ssm_dan-no_da-online_tta"): 139434, ("openbmi", "ssm_dan-online_tta"): 139566}

runs = defaultdict(list)
for r in rows:
    runs[(r["dataset"], r["model"])].append(r)

out = ["# Seed results (chưa đưa vào bài báo)", "",
       "Acc theo %, kappa thô. Mean ± std qua subject (ddof=0, khớp log run); dòng across seeds = mean ± std (ddof=1) của các seed mean. Nguồn: `per_subject.csv`.",
       "Seed đánh dấu (paper): khôi phục từ bảng bài báo (chỉ có test acc/kappa theo subject; acc làm tròn về số trial: bcic2a 288, bcic2b 320 (S2: 280); kappa = (acc − 1/K)/(1 − 1/K) với K lớp); các cột khác để trống, dòng across seeds ghi n khi thiếu seed. subject_id 0 (paper-mean): chỉ có giá trị trung bình từ bảng ablation của bài báo; no_ra-no_da seed 0 khớp no_tta_acc (cột \"Without RA and DA\" của bài báo là kết quả trước IM-TTA).", ""]
# ---- summary: one row per model, mean ± std over seed means ----
N_SUBJECTS = {"openbmi": 54}  # seeds with fewer targets are left out of the summary
SUM = [("test_acc", "test_acc (%)"), ("test_kappa", "κ"), ("no_tta_acc", "no_tta_acc (%)"),
       ("train_time_min", "train (phút)"), ("cpu_latency_ms", "CPU (ms)")]
from progress import progress_lines
out += ["## Tiến độ", "", "(p) = seed 0 khôi phục từ bài báo. Model×seed đã đủ không liệt kê.", "", "```", *progress_lines(), "```", ""]
for ds in sorted({d for d, _ in runs}):
    items = []
    for (d, model), rs in runs.items():
        if d != ds:
            continue
        seeds = sorted({int(r["seed"]) for r in rs})
        # OpenBMI runs come in subject-range parts: a seed enters the summary only once all 54 targets are in.
        nsub = {s_: len({r["subject_id"] for r in rs if int(r["seed"]) == s_}) for s_ in seeds}
        # a paper-mean row (subject_id 0) stands for a complete seed until a rerun of that seed has all targets
        full = {int(r["seed"]) for r in rs if int(float(r["subject_id"])) == 0}
        need = N_SUBJECTS.get(ds, 0)
        done = {s_ for s_ in full if len({r["subject_id"] for r in rs if int(r["seed"]) == s_ and int(float(r["subject_id"])) > 0}) >= max(need, 1)}
        rs = [r for r in rs if not (int(r["seed"]) in full and ((int(float(r["subject_id"])) == 0) == (int(r["seed"]) in done)))]
        nsub = {s_: len({r["subject_id"] for r in rs if int(r["seed"]) == s_}) for s_ in seeds}
        partial = [s_ for s_ in seeds if s_ not in full and nsub[s_] < N_SUBJECTS.get(ds, 0)]
        if partial:
            note = ", ".join(f"s{s_}: {nsub[s_]}/{N_SUBJECTS[ds]}" for s_ in partial)
            seeds = [s_ for s_ in seeds if s_ not in partial]
            rs = [r for r in rs if int(r["seed"]) in seeds]
            if not seeds:
                n_par = PARAMS_DS.get((ds, model), PARAMS.get(model))
                par = f"{n_par/1000:.1f}" if n_par else "—"
                cells = [model, "—", f"chưa đủ subject ({note})", "", "", "", "", par]
                items.append((float("inf"), "| " + " | ".join(cells) + " |"))
                continue
        cells = []
        for m, _ in SUM:
            xs = [st.mean(v) for sd_ in seeds
                  if (v := [float(r[m]) for r in rs if int(r["seed"]) == sd_ and r.get(m, "") != ""])]
            if not xs:
                cells.append("—")
            elif len(xs) == 1:
                cells.append(fmt(xs[0], m) + ("" if len(seeds) == 1 else " (n=1)"))
            else:
                cells.append(f"{fmt(st.mean(xs), m)} ± {fmt(sd_seed(xs), m)}"
                             + ("" if len(xs) == len(seeds) else f" (n={len(xs)})"))
        acc = st.mean([st.mean(v) for sd_ in seeds if (v := [float(r["test_acc"]) for r in rs if int(r["seed"]) == sd_ and r["test_acc"] != ""])])
        n_par = PARAMS_DS.get((ds, model), PARAMS.get(model))
        par = f"{n_par/1000:.1f}" if n_par else "—"
        items.append((acc, f"| {model} | {','.join(map(str, seeds))}" + (f" (đang chạy {note})" if partial else "") + " | " + " | ".join(cells) + f" | {par} |"))
    out += [f"## Tổng hợp — {ds} (mean ± std qua các seed, ddof=1)", "",
            "| model | seeds | " + " | ".join(h for _, h in SUM) + " | params (K) |",
            "|" + "---|" * (len(SUM) + 3)]
    out += [row for _, row in sorted(items)]
    out += ["", "Thời gian/latency phụ thuộc máy chạy từng seed (Kaggle), chỉ nên so sánh thô. (n=k): chỉ k seed có cột đó.", "Các run `*-online_tta`: no_tta_acc là cùng luồng online nhân quả nhưng không có bước InfoMax (BN vẫn dùng thống kê cửa sổ 8 trial target), khác no_tta_acc của run offline (BN dùng thống kê source).", ""]

for (ds, model), rs in sorted(runs.items()):
    seeds = sorted({int(r["seed"]) for r in rs})
    subs = sorted({int(r["subject_id"]) for r in rs})
    M = [m for m in ALL_M if any(r.get(m, "") != "" for r in rs)]  # only metrics this model reports
    out += [f"## {model} — {ds}", ""]
    # per-seed summary
    out += ["| seed | n | " + " | ".join(M) + " |", "|" + "---|" * (len(M) + 2)]
    seed_means = defaultdict(list)
    for s in seeds:
        sr = [r for r in rs if int(r["seed"]) == s]
        cells = []
        for m in M:
            xs = [float(r[m]) for r in sr if r[m] != ""]
            if not xs:
                cells.append("—")
                continue
            seed_means[m].append(st.mean(xs))
            cells.append(f"{fmt(st.mean(xs), m)} ± {fmt(sd(xs), m)}")
        src = "/".join(sorted({r.get("source", "run") for r in sr}))
        tag = "" if src == "run" else f" ({src})"
        out.append(f"| {s}{tag} | {len(sr)} | " + " | ".join(cells) + " |")
    if len(seeds) > 1:
        def across(xs, m):
            if not xs:
                return "—"
            if len(xs) == 1:
                return f"{fmt(xs[0], m)} (n=1)"
            tail = "" if len(xs) == len(seeds) else f" (n={len(xs)})"
            return f"{fmt(st.mean(xs), m)} ± {fmt(sd_seed(xs), m)}{tail}"
        cells = [across(seed_means[m], m) for m in M]
        out.append(f"| **across seeds** | {len(seeds)} | " + " | ".join(cells) + " |")
    out.append("")
    # per-subject test_acc by seed
    out += ["test_acc (%) theo subject:", "",
            "| subject | " + " | ".join(f"s{s}" for s in seeds) + (" | mean | std |" if len(seeds) > 1 else " |"),
            "|" + "---|" * (len(seeds) + 1 + (2 if len(seeds) > 1 else 0))]
    for sub in [x for x in subs if x != 0]:  # 0 = paper-mean row, no per-subject value
        xs = []
        cells = []
        for s in seeds:
            v = [float(r["test_acc"]) for r in rs if int(r["seed"]) == s and int(r["subject_id"]) == sub and r["test_acc"] != ""]
            cells.append(fmt(v[0], "test_acc") if v else "—")
            xs += v
        tail = f" | {100*st.mean(xs):.2f} | {100*sd_seed(xs):.2f} |" if len(seeds) > 1 else " |"
        out.append(f"| {sub} | " + " | ".join(cells) + tail)
    out.append("")

(HERE / "SEED_RESULTS.md").write_text("\n".join(out))
print("\n".join(out))
