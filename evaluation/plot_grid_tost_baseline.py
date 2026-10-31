"""Grafici della griglia RRF/WRRF (famiglia qt5qt5) con la baseline del sistema singolo potato.
Figure: nDCG@10 e Recall@1000 (rel>=2) su DL19, DL20, DL-Hard; MRR@10 su Dev small (4980 query).
Due orientamenti:
  by_lex   - pannello = BM25 potato al L%, asse x = TAS-B potato, baseline = TAS-B da solo
  by_dense - pannello = TAS-B potato al D%, asse x = BM25 potato, baseline = BM25 da solo
Ogni curva ha i pallini del TOST rispetto al PROPRIO completo."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FUSION_SRC = [Path("results/grid_tost/all_tests.csv"), Path("results/grid_tost_dev/fusion_tests.csv")]
SINGLE_SRC = [Path("results/single_tost/all_tests.csv"), Path("results/grid_tost_dev/single_tests.csv")]
OUT = {"by_lex": Path("results/grid_tost/plots_baseline_by_lex"),
       "by_dense": Path("results/grid_tost/plots_baseline_by_dense")}
FAMILY = "qt5qt5"
LEVELS = (10, 20, 30, 40, 50, 60, 70)
FIGURES = [("dl19", "nDCG@10"), ("dl20", "nDCG@10"), ("dlhard", "nDCG@10"),
           ("dl19", "R(rel=2)@1000"), ("dl20", "R(rel=2)@1000"), ("dlhard", "R(rel=2)@1000"),
           ("devsmall", "RR@10")]
DATASETS = {"dl19": "TREC DL19", "dl20": "TREC DL20", "dlhard": "TREC DL-Hard",
            "devsmall": "MS MARCO Dev small"}
MEASURES = {"nDCG@10": ("nDCG@10", "ndcg10"),
            "R(rel=2)@1000": ("Recall@1000 (rel ≥ 2)", "recall1000"),
            "RR@10": ("MRR@10", "mrr10")}
FUSIONS = {"rrf": ("RRF (α = 0.5)", "#2a78d6"),
           "wrrf": ("WRRF (α tarato)", "#eb6834")}
BASE_COLOR = "#3a9c5a"
ORIENT = {  # pannello fisso, asse x, baseline (sistema singolo), etichette
    "by_lex":   dict(panel="lex", x="dense", base="dense_qt5", base_label="TAS-B da solo",
                     title="BM25 potato al {}%", xlabel="TAS-B potato (%)"),
    "by_dense": dict(panel="dense", x="lex", base="bm25_qt5", base_label="BM25 da solo",
                     title="TAS-B potato al {}%", xlabel="BM25 potato (%)"),
}


def load():
    fus = pd.concat([pd.read_csv(f) for f in FUSION_SRC], ignore_index=True)
    fus = fus[fus["family"] == FAMILY].copy()
    lv = fus["config"].str.extract(r"L(\d+)_D(\d+)").astype(int)
    fus["lex"], fus["dense"] = lv[0], lv[1]
    single = pd.concat([pd.read_csv(f) for f in SINGLE_SRC], ignore_index=True)
    return fus, single


def series(ax, x, y, full, eq, color, ls="-"):
    ax.axhline(full, color=color, ls="--", lw=1, alpha=0.8, zorder=1)
    ax.plot(x, y, color=color, lw=1.8, ls=ls, zorder=2)
    ax.scatter(x[~eq], y[~eq], s=26, facecolor="white", edgecolor=color, lw=1.4, zorder=3)
    ax.scatter(x[eq], y[eq], s=26, color=color, zorder=4)


def legend_cell(ax, base_label):
    ax.axis("off")
    handles = []
    for label, color in list(FUSIONS.values()) + [(base_label, BASE_COLOR)]:
        name = label.split(" (")[0]
        handles.append(Line2D([], [], color=color, lw=1.8, label=label))
        handles.append(Line2D([], [], color=color, lw=1, ls="--", label=f"{name} completo"))
    handles += [Line2D([], [], ls="", marker="o", color="#555555", label="equivalente al proprio completo"),
                Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="#555555",
                       label="non equivalente")]
    ax.legend(handles=handles, loc="center", frameon=False, fontsize=8.5)


def figure(fus, single, ds, measure, orient):
    o = ORIENT[orient]
    sub = fus[(fus["dataset"] == ds) & (fus["measure"] == measure)]
    base = single[(single["dataset"] == ds) & (single["measure"] == measure)
                  & (single["system"] == o["base"])].sort_values("pruned")
    if sub.empty or base.empty:
        print(f"  dati mancanti per {ds} {measure} ({orient}): salto")
        return
    ylabel, slug = MEASURES[measure]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True, sharey=True)
    axes = axes.ravel()
    for i, lv in enumerate(LEVELS):
        ax = axes[i]
        panel = sub[sub[o["panel"]] == lv]
        for fu, (_, color) in FUSIONS.items():
            g = panel[panel["fusion"] == fu].sort_values(o["x"])
            series(ax, g[o["x"]], g["mean"], g["mean_full"].iloc[0], g["p_equiv"] < 0.05, color)
        series(ax, base["pruned"], base["mean"], base["mean_full"].iloc[0],
               base["p_equiv"] < 0.05, BASE_COLOR, ls="-.")
        ax.set_title(o["title"].format(lv), fontsize=10)
        ax.set_xticks(LEVELS)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        if i % 4 == 0:
            ax.set_ylabel(ylabel)
        if i >= 3:
            ax.set_xlabel(o["xlabel"])
            ax.xaxis.set_tick_params(labelbottom=True)
    legend_cell(axes[7], o["base_label"])
    fig.suptitle(f"{DATASETS[ds]} — {ylabel} — BM25 e TAS-B potati con QualT5", fontsize=12)
    fig.tight_layout()
    OUT[orient].mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT[orient] / f"{ds}_{slug}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("salvato:", OUT[orient] / f"{ds}_{slug}.png")


def main():
    fus, single = load()
    for orient in ORIENT:
        for ds, measure in FIGURES:
            figure(fus, single, ds, measure, orient)


if __name__ == "__main__":
    main()