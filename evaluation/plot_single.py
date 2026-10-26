from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")                                   # niente finestra: salva solo i file
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SRC = Path("results/single_tost/all_tests.csv")
OUT = Path("results/single_tost/plots")

DATASETS = {"dl19": "TREC DL'19", "dl20": "TREC DL'20", "dlhard": "TREC DL-Hard"}
METRICS = {"nDCG@10": "nDCG@10",
           "R(rel=2)@1000": "Recall@1000 (rel ≥ 2)",
           "RR(rel=2)@10": "MRR@10 (rel ≥ 2)"}
# colonna -> curve da disegnare: (nome sistema in all_tests.csv, etichetta, colore)
PANELS = {"BM25":  [("bm25_qt5",  "QualT5-Base", "#2a78d6")],
          "TAS-B": [("dense_qt5", "QualT5-Base", "#2a78d6"),
                    ("dense_qds", "QDS",         "#eb6834")]}

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)


def main():
    df = pd.read_csv(SRC)
    OUT.mkdir(parents=True, exist_ok=True)

    for ds, ds_title in DATASETS.items():
        fig, axes = plt.subplots(len(METRICS), len(PANELS), figsize=(9, 9.5), sharex=True)
        fig.patch.set_facecolor(SURFACE)

        for i, (measure, m_label) in enumerate(METRICS.items()):
            for j, (col_title, curves) in enumerate(PANELS.items()):
                ax = axes[i, j]
                full = None
                for system, label, color in curves:
                    sub = (df[(df.dataset == ds) & (df.system == system) & (df.measure == measure)]
                           .sort_values("pruned"))
                    full = sub["mean_full"].iloc[0]
                    x = [0] + sub["pruned"].tolist()           # 0 = indice completo
                    y = [full] + sub["mean"].tolist()
                    ax.plot(x, y, color=color, lw=2, label=label, zorder=2)
                    eq = sub[sub["p_equiv"] < 0.05]            # pallino: equivalente (TOST)
                    ax.scatter(eq["pruned"], eq["mean"], s=60, color=color,
                               edgecolor=SURFACE, linewidth=1.5, zorder=3)
                ax.axhline(full, ls=(0, (4, 3)), lw=1.2, color=INK2, zorder=1,
                           label="Indice completo")
                style(ax)
                if j == 0:
                    ax.set_ylabel(m_label, color=INK, fontsize=10)
                if i == 0:
                    ax.set_title(col_title, color=INK, fontsize=12)
                if i == len(METRICS) - 1:
                    ax.set_xlabel("% di documenti potati", color=INK2)
                    ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70])

        # legenda unica in basso
        handles = [Line2D([], [], ls=(0, (4, 3)), lw=1.2, color=INK2),
                   Line2D([], [], lw=2, color="#2a78d6"),
                   Line2D([], [], lw=2, color="#eb6834"),
                   Line2D([], [], ls="", marker="o", markersize=7, color=INK2)]
        labels = ["Indice completo", "QualT5-Base", "QDS",
                  "Equivalente al completo (TOST, −5%)"]
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
                   fontsize=9, labelcolor=INK)
        fig.suptitle(ds_title, color=INK, fontsize=13, y=0.995)
        fig.tight_layout(rect=(0, 0.04, 1, 0.98))

        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"{ds}_single.{ext}", dpi=200, facecolor=SURFACE)
        plt.close(fig)
        print("salvato:", OUT / f"{ds}_single.png")


if __name__ == "__main__":
    main()