"""Energy drift vs. gain of the session-specific RA reference: three panels side by side.

x: energy ratio from analysis/energy_drift.csv (energy_drift.py).
y: per-target accuracy of ssm_dan-per_session_ra minus ssm_dan, averaged over the seeds in
   which both have per-target results (ssm-dan-main/seed_runs/per_subject.csv).

    python analysis/make_energy_figure.py [path/to/ssm-dan-main]
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "ssm-dan-main"
OUT = HERE.parent / "docs/elsevier_bspc_template/original/elsarticle/figures"

INK, MUTED, GRID, LINE = "#1f1f1e", "#6b6b68", "#e4e3df", "#9a9a96"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "pdf.fonttype": 42})

d = pd.read_csv(ROOT / "seed_runs/per_subject.csv")
E = pd.read_csv(HERE / "energy_drift.csv")
PANELS = [("bcic2a", "(a) BCI IV-2a", "#eb6834", "s"),
          ("bcic2b", "(b) BCI IV-2b", "#1baf7a", "^"),
          ("zhou2016", "(c) Zhou2016", "#8e5bd0", "D"),
          ("openbmi", "(d) OpenBMI", "#2a78d6", "o")]

fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.6), sharex=False)
for ax, (ds, title, col, mk) in zip(axes, PANELS):
    x = d[d.dataset == ds]
    n = {"bcic2a": 9, "bcic2b": 9, "zhou2016": 4, "openbmi": 54}[ds]
    full = lambda m: {k for k, g in x[x.model == m].groupby("seed") if g.subject_id.nunique() >= n}
    seeds = sorted(full("ssm_dan") & full("ssm_dan-per_session_ra"))
    acc = lambda m: x[(x.model == m) & x.seed.isin(seeds)].groupby("subject_id").test_acc.mean() * 100
    gain = acc("ssm_dan-per_session_ra") - acc("ssm_dan")
    e = E[E.dataset == ds].set_index("subject_id").energy_ratio.loc[gain.index]
    ax.axhline(0, color=LINE, lw=0.8)
    ax.axvline(1, color=LINE, lw=0.8, ls=":")
    ax.scatter(e, gain, s=22 if ds == "openbmi" else 34, color=col, marker=mk,
               edgecolor="white", lw=0.7, zorder=3)
    rho, p = spearmanr(e, gain)
    if len(gain) >= 6:
        ax.text(0.0, 1.02, rf"$\rho$ = {rho:.2f}, $p$ = {p:.3f}", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_title(title, fontsize=9, loc="left", color=INK, pad=14)
    ax.set_xscale("log")
    ticks = {"openbmi": [0.5, 1, 2, 4, 7], "bcic2a": [1, 2, 5], "bcic2b": [0.9, 1, 1.2], "zhou2016": [0.8, 1, 1.25]}[ds]
    lo, hi = e.min() / 1.12, e.max() * 1.12
    ax.set_xlim(min(lo, 0.9), max(hi, 1.1))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([t for t in ticks if min(lo, 0.9) <= t <= max(hi, 1.1)],
                  [f"{t:g}" for t in ticks if min(lo, 0.9) <= t <= max(hi, 1.1)])
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    print(ds, "seeds", seeds, "n", len(gain), "mean gain %.2f" % gain.mean(), "rho %.2f p %.3f" % (rho, p))
axes[0].set_ylabel("Gain (points)")
fig.supxlabel("Evaluation / reference trial energy after RA with the fixed reference (log scale)", fontsize=9, y=0.02)
fig.tight_layout()
fig.savefig(OUT / "energy_gain.pdf", bbox_inches="tight")
fig.savefig(OUT / "energy_gain.png", dpi=200, bbox_inches="tight")
