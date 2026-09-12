"""
Scatterplot matrix (SPLOM) of the routing features, coloured by which system
won the query.

The job of the figure is one question: do the two classes separate in ANY
two-dimensional projection of the feature space? Every panel is one candidate
projection, the diagonal is the one-dimensional marginal per feature, and the
AUC on the diagonal is that marginal's separation as a number.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score

sys.path.append(".")
from data.feature_groups import encode_labels, feature_columns

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--src", default="./features.parquet")
parser.add_argument("--out", default="./artifacts/plots/feature_splom.png")
parser.add_argument("--features", nargs="+", default=None,
                    help="which features to plot; by default the --top most "
                         "separating ones by AUC")
parser.add_argument("--top", type=int, default=7,
                    help="how many features, ranked by |AUC - 0.5|. A full 32x32 "
                         "matrix is 1024 panels and reads as noise; 6-8 is the "
                         "range where the panels are still large enough to see")
args = parser.parse_args()
SRC, OUT, FEATURES, TOP = args.src, args.out, args.features, args.top

# Validated categorical slots 1 and 2 (all-pairs, light surface):
# CVD dE 24.7, normal-vision dE 33.6. Marker shape carries identity too, so
# the figure survives greyscale printing and colour-blind readers.
C_BM25, C_SEM = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#1a1a1a", "#5c5c5c", "#dcdcdc"

d = pd.read_parquet(SRC)
y = encode_labels(d["label"]).to_numpy()        # 0 = bm25, 1 = semantic
cols = feature_columns(d)

auc = {}
for c in cols:
    m = d[c].notna()
    if m.sum() < 50 or d.loc[m, c].nunique() < 3:
        continue
    a = roc_auc_score(y[m.to_numpy()], d.loc[m, c])
    auc[c] = max(a, 1 - a)

feats = FEATURES or sorted(auc, key=auc.get, reverse=True)[:TOP]
k = len(feats)
print(f"{len(d)} query, {k} feature: {feats}")

fig, axes = plt.subplots(k, k, figsize=(2.05 * k, 2.05 * k),
                         sharex="col", facecolor="#fcfcfb")
mask = {0: y == 0, 1: y == 1}

for i, fy in enumerate(feats):
    for j, fx in enumerate(feats):
        ax = axes[i, j]
        ax.set_facecolor("#fcfcfb")
        for s in ax.spines.values():
            s.set_color(GRID)
            s.set_linewidth(0.6)
        ax.tick_params(colors=MUTED, labelsize=6.5, length=2, width=0.6)

        if i == j:
            # The marginal. Shared bins so the two histograms are comparable,
            # step outlines rather than filled bars so neither class hides
            # the other.
            v = d[fy].dropna()
            bins = np.linspace(v.min(), v.max(), 26)
            for cls, col in ((0, C_BM25), (1, C_SEM)):
                ax.hist(d.loc[mask[cls], fy].dropna(), bins=bins, density=True,
                        histtype="step", color=col, linewidth=1.4)
            ax.set_yticks([])
            # Headroom reserved before the label is placed: at 26 bins the
            # taller histogram reaches the top of the panel and a centred
            # caption lands on top of it.
            ax.set_ylim(top=ax.get_ylim()[1] * 1.26)
            ax.text(0.04, 0.95, f"AUC {auc.get(fy, float('nan')):.3f}",
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=7.5, color=MUTED)
        else:
            # 1721 points per panel: small semi-transparent marks, which is
            # the density-appropriate choice. Large opaque markers would fill
            # every panel and hide the overlap the figure exists to show.
            for cls, col, mk in ((0, C_BM25, "o"), (1, C_SEM, "^")):
                sel = mask[cls]
                ax.scatter(d.loc[sel, fx], d.loc[sel, fy], s=5.5, marker=mk,
                           c=col, alpha=0.42, linewidths=0)
            ax.grid(True, color=GRID, linewidth=0.4, alpha=0.6)
            ax.set_axisbelow(True)

        if j == 0:
            ax.set_ylabel(fy, fontsize=7.5, color=INK)
        if i == k - 1:
            ax.set_xlabel(fx, fontsize=7.5, color=INK)
        if j != 0:
            ax.set_yticklabels([])

fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C_BM25, ms=6,
                           label="vince BM25"),
                    Line2D([], [], marker="^", ls="", color=C_SEM, ms=6,
                           label="vince il denso")],
           loc="upper right", frameon=False, fontsize=9, labelcolor=INK,
           bbox_to_anchor=(0.995, 0.995))
fig.suptitle("Coppie di feature, colorate per sistema vincente",
             fontsize=12, color=INK, x=0.02, ha="left", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.975))
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=150, facecolor=fig.get_facecolor())
print(f"scritta {OUT}")
