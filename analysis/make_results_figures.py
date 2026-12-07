"""Results figures for the paper (no retraining; data from seed_runs/per_subject.csv and the ablation table).

    python analysis/make_results_figures.py

Writes figures/subject_paired.pdf and figures/ablation_delta.pdf next to the paper.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd

CSV = Path(r"D:\ssm-dan-main\seed_runs\per_subject.csv")
OUT = Path(__file__).resolve().parents[1] / "docs/elsevier_bspc_template/original/elsarticle/figures"

BLUE, ORANGE = "#2a78d6", "#eb6834"          # categorical slots 1-2 (validated pair)
INK, MUTED, GRID = "#1f1f1e", "#6b6b68", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "pdf.fonttype": 42})

# ---------------------------------------------------------------- figure 1
DATASETS = [("bcic2a", "BCI IV-2a"), ("bcic2b", "BCI IV-2b"), ("zhou2016", "Zhou2016")]
BASELINES = {"eegconformer": "EEG Conformer", "atcnet": "ATCNet", "tcformer": "TCFormer",
             "eegencoder": "EEGEncoder", "satransnet": "SATrans-Net", "rmetnet": "RMETNet",
             "ttime": "T-TIME", "bft": "BFT"}

d = pd.read_csv(CSV)
d = d[d.subject_id > 0]


def per_target(ds, model):
    x = d[(d.dataset == ds) & (d.model == model)]
    assert sorted(x.seed.unique()) == [0, 1, 2], (ds, model)
    return x.groupby("subject_id").test_acc.mean() * 100


fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1, 1]})
for ax, (ds, title) in zip(axes, DATASETS):
    means = {m: per_target(ds, m).mean() for m in BASELINES}
    best = max(means, key=means.get)
    b, s = per_target(ds, best), per_target(ds, "ssm_dan")
    for sid in s.index:
        up = s[sid] >= b[sid]
        ax.plot([0, 1], [b[sid], s[sid]], color=BLUE if up else ORANGE, lw=1.2, alpha=0.85, zorder=2)
    ax.scatter(np.zeros(len(b)), b, s=22, color="white", edgecolor=ORANGE, lw=1.4, zorder=3)
    ax.scatter(np.ones(len(s)), s, s=22, color=BLUE, edgecolor="white", lw=0.8, zorder=3)
    ax.plot([0, 1], [b.mean(), s.mean()], color=INK, lw=2.0, zorder=4)
    wins = int((s > b).sum())
    ax.set_title(f"{title}", color=INK, fontsize=10, loc="left", pad=14)
    ax.text(0.0, 1.0, f"SSM-DAN higher on {wins}/{len(s)} targets", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_xticks([0, 1], [BASELINES[best], "SSM-DAN"])
    ax.set_xlim(-0.35, 1.35)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Target accuracy (%)")
fig.tight_layout(w_pad=1.5)
fig.savefig(OUT / "subject_paired.pdf", bbox_inches="tight")
fig.savefig(OUT / "subject_paired.png", dpi=200, bbox_inches="tight")

# ---------------------------------------------------------------- figure 2
VARIANTS = ["Source-\nonly", "Without\nRA", "Without\nDA", "Without\nRA and DA", "Without\nIM-TTA", "Session-\nspecific RA"]
ABL = {  # Table ablation, accuracy (%), three-seed means; last value = complete model (session-1 RA)
    "BCI IV-2a": [62.69, 70.23, 71.17, 61.50, 71.22, 77.24, 75.66],
    "BCI IV-2b": [80.64, 83.87, 83.15, 80.27, 83.78, 84.49, 84.35],
    "Zhou2016":  [73.67, 85.89, 82.00, 75.39, 78.56, 84.44, 83.94],
    "OpenBMI":   [80.71, 83.46, 80.32, 80.18, 76.05, 83.62, 79.75],
}
rows = list(ABL)
delta = np.array([[v - ABL[r][-1] for v in ABL[r][:-1]] for r in rows])
cmap = LinearSegmentedColormap.from_list("div", ["#c9372c", "#f0efec", "#2a78d6"])
lim = np.abs(delta).max()
fig, ax = plt.subplots(figsize=(6.4, 2.6))
im = ax.imshow(delta, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
for i in range(delta.shape[0]):
    for j in range(delta.shape[1]):
        v = delta[i, j]
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(v) > 0.55 * lim else INK)
ax.set_xticks(range(len(VARIANTS)), VARIANTS, fontsize=8)
ax.set_yticks(range(len(rows)), rows)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xticks(np.arange(-0.5, len(VARIANTS)), minor=True)
ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
ax.grid(which="minor", color="white", lw=2)
ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("Accuracy change vs. SSM-DAN\n(session-1 RA), points", fontsize=8)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig(OUT / "ablation_delta.pdf", bbox_inches="tight")
fig.savefig(OUT / "ablation_delta.png", dpi=200, bbox_inches="tight")
print("ok")

# ---------------------------------------------------------------- figure 3
# Energy drift (SSM-DAN/seed_runs/energy_drift.csv, from analysis_energy_drift.py) against the gain
# of the session-specific RA reference over the session-1 reference, per target, averaged over the
# seeds in which both variants have per-target results (2a: 0-2; 2b and OpenBMI: 1-2).
from scipy.stats import spearmanr

E = pd.read_csv(CSV.parent / "energy_drift.csv")
AQUA = "#1baf7a"
fig, ax = plt.subplots(figsize=(3.6, 3.0))
ax.axhline(0, color="#9a9a96", lw=0.8)
ax.axvline(1, color="#9a9a96", lw=0.8, ls=":")
for ds, name, col in (("openbmi", "OpenBMI", BLUE), ("bcic2a", "BCI IV-2a", ORANGE), ("bcic2b", "BCI IV-2b", AQUA)):
    x = d[(d.dataset == ds)]
    seeds = sorted(set(x[x.model == "ssm_dan"].seed) & set(x[x.model == "ssm_dan-per_session_ra"].seed))
    acc = lambda m: x[(x.model == m) & x.seed.isin(seeds)].groupby("subject_id").test_acc.mean() * 100
    gain = acc("ssm_dan-per_session_ra") - acc("ssm_dan")
    e = E[E.dataset == ds].set_index("subject_id").energy_ratio.loc[gain.index]
    ax.scatter(e, gain, s=26 if ds == "openbmi" else 34, color=col, edgecolor="white", lw=0.8,
               zorder=3, label=name, marker="o" if ds == "openbmi" else ("s" if ds == "bcic2a" else "^"))
    if ds == "openbmi":
        rho, p = spearmanr(e, gain)
ax.set_xscale("log")
ax.set_xticks([0.5, 1, 2, 4, 7], ["0.5", "1", "2", "4", "7"])
ax.text(0.97, 0.03, "OpenBMI: Spearman rho = %.2f, p = %.3f" % (rho, p), transform=ax.transAxes,
        ha="right", va="bottom", fontsize=7.5, color=MUTED)
ax.set_xlabel("Evaluation / reference trial energy\nafter session-1 RA")
ax.set_ylabel("Gain from session-specific\nRA (points)")
ax.legend(frameon=False, fontsize=7.5, loc="upper left", handletextpad=0.3)
ax.grid(color=GRID, lw=0.6)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "energy_gain.pdf", bbox_inches="tight")
fig.savefig(OUT / "energy_gain.png", dpi=200, bbox_inches="tight")
print("fig3 ok", rho, p)
