"""Two results figures from seed_runs/per_subject.csv (no training).

tta_gain.pdf     per target: accuracy after Stage 1 (no_tta_acc) vs. gain from IM-TTA
                 (test_acc - no_tta_acc), averaged over the seeds with all targets.
seed_spread.pdf  per method: mean accuracy of each seed (dots) and their mean (bar).

    python analysis/make_tta_seed_figures.py [path/to/ssm-dan-main]
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "ssm-dan-main"
OUT = HERE.parent / "docs/elsevier_bspc_template/original/elsarticle/figures"

INK, MUTED, GRID, LINE = "#1f1f1e", "#6b6b68", "#e4e3df", "#9a9a96"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "pdf.fonttype": 42})

d = pd.read_csv(ROOT / "seed_runs/per_subject.csv")
d = d[d.subject_id.astype(str).str.isdigit()].copy()
d["subject_id"] = d.subject_id.astype(int)
N = {"bcic2a": 9, "bcic2b": 9, "zhou2016": 4, "openbmi": 54}


def full_seeds(x, n):
    return sorted(k for k, g in x.groupby("seed") if g.subject_id.nunique() >= n)


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


# ------------------------------------------------------------------ IM-TTA gain
PANELS = [("bcic2a", "(a) BCI IV-2a"), ("bcic2b", "(b) BCI IV-2b"),
          ("zhou2016", "(c) Zhou2016"), ("openbmi", "(d) OpenBMI")]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.5))
for ax, (ds, title) in zip(axes, PANELS):
    x = d[(d.model == "ssm_dan") & (d.dataset == ds)]
    seeds = full_seeds(x, N[ds])
    g = x[x.seed.isin(seeds)].groupby("subject_id")[["no_tta_acc", "test_acc"]].mean() * 100
    gain = g.test_acc - g.no_tta_acc
    ax.axhline(0, color=LINE, lw=0.8)
    ax.scatter(g.no_tta_acc, gain, s=16 if ds == "openbmi" else 30,
               c=[BLUE if v >= 0 else ORANGE for v in gain], edgecolor="white", lw=0.6, zorder=3)
    up = int((gain > 0).sum())
    p = wilcoxon(gain).pvalue if len(gain) >= 6 else float("nan")
    ptxt = "" if p != p else (", $p$ < 0.001" if p < 0.001 else f", $p$ = {p:.3f}")
    ax.text(0.0, 1.02, f"{up}/{len(gain)} higher{ptxt}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_title(title, fontsize=9, loc="left", color=INK, pad=14)
    style(ax)
    print(f"{ds} seeds {seeds} mean gain {gain.mean():.2f} [{gain.min():.2f}, {gain.max():.2f}] "
          f"higher {up}/{len(gain)} p {p:.4f}")
axes[0].set_ylabel("IM-TTA gain (points)")
fig.supxlabel("Accuracy after Stage 1, before IM-TTA (%)", fontsize=9, y=0.02)
fig.tight_layout()
fig.savefig(OUT / "tta_gain.pdf", bbox_inches="tight")
fig.savefig(OUT / "tta_gain.png", dpi=200, bbox_inches="tight")

# ------------------------------------------------------------------ seed spread
# Rows in the column order of the results tables: (label, model, accuracy column).
ROWS = [("EEG Conformer", "eegconformer", "test_acc"), ("ATCNet", "atcnet", "test_acc"),
        ("TCFormer", "tcformer", "test_acc"), ("EEGEncoder", "eegencoder", "test_acc"),
        ("SATrans-Net", "satransnet", "test_acc"),
        ("SSM-DAN (source-only)", "ssm_dan-source_only", "test_acc"),
        ("RMETNet", "rmetnet", "test_acc"),
        ("SSM-DAN (Stage 1 UDA)", "ssm_dan", "no_tta_acc"),
        ("T-TIME", "ttime", "test_acc"), ("BFT", "bft", "test_acc"),
        ("SSM-DAN (IM-TTA)", "ssm_dan-no_da", "test_acc"),
        ("SSM-DAN", "ssm_dan", "test_acc")]
LIGHT = "#8fb8ea"
fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.3), sharey=True, sharex=True)
for ax, (ds, title) in zip(axes, PANELS[:3]):
    for i, (label, m, col_name) in enumerate(ROWS):
        x = d[(d.model == m) & (d.dataset == ds)]
        per = x[x.seed.isin(full_seeds(x, N[ds]))].groupby("seed")[col_name].mean() * 100
        dev = per - per.mean()
        final, ours = label == "SSM-DAN", label.startswith("SSM-DAN")
        col = BLUE if final else (LIGHT if ours else "#a3a39e")
        if final:
            ax.axhspan(i - 0.45, i + 0.45, color="#e3eefb", zorder=0)
        ax.hlines(i, dev.min(), dev.max(), color=col, lw=5 if final else 4,
                  alpha=0.9 if ours else 0.7, capstyle="round", zorder=2)
        ax.scatter(dev, [i] * len(dev), s=12, color=INK if final else MUTED, zorder=3)
        print(f"{ds:9s} {label:24s} seeds {list(per.index)} SD {per.std():.2f} range {dev.max() - dev.min():.2f}")
    ax.axvline(0, color=LINE, lw=0.8)
    ax.set_title(title, fontsize=9, loc="left", color=INK)
    style(ax)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(ROWS)), [r[0] for r in ROWS])
for lab in axes[0].get_yticklabels():
    if lab.get_text().startswith("SSM-DAN"):
        lab.set_color(BLUE)
        if lab.get_text() == "SSM-DAN":
            lab.set_fontweight("bold")
axes[0].invert_yaxis()
fig.tight_layout()
fig.savefig(OUT / "seed_spread.pdf", bbox_inches="tight")
fig.savefig(OUT / "seed_spread.png", dpi=200, bbox_inches="tight")
