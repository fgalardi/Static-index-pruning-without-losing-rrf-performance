"""Grafici della griglia RRF/WRRF "al rovescio" (famiglia qt5qt5: BM25 e TAS-B potati con QualT5).
Una figura per query set x metrica; 7 pannelli, uno per livello del TAS-B potato;
in ogni pannello il BM25 potato dal 10 al 70%. Pallino pieno: TOST equivalente al completo."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SRC = Path("results/grid_tost/all_tests.csv")
OUT = Path("results/grid_tost/plots_by_dense")
FAMILY = "qt5qt5"
LEVELS = (10, 20, 30, 40, 50, 60, 70)
DATASETS = {"dl19": "TREC DL19", "dl20": "TREC DL20", "dlhard": "TREC DL-Hard"}
MEASURES = {"nDCG@10": ("nDCG@10", "ndcg10"),
            "R(rel=2)@1000": ("Recall@1000 (rel ≥ 2)", "recall1000"),
            "RR(rel=2)@10": ("MRR@10 (rel ≥ 2)", "mrr10")}
FUSIONS = {"rrf": ("RRF (α = 0.5)", "#2a78d6"),
           "wrrf": ("WRRF (α tarato)", "#eb6834")}


def load():
    df = pd.read_csv(SRC)
    df = df[df["family"] == FAMILY].copy()
    lv = df["config"].str.extract(r"L(\d+)_D(\d+)").astype(int)
    df["lex"], df["dense"] = lv[0], lv[1]
    return df


def panel(ax, sub):
    for fusion, (_, color) in FUSIONS.items():
        g = sub[sub["fusion"] == fusion].sort_values("lex")
        if g.empty:
            continue
        ax.axhline(g["mean_full"].iloc[0], color=color, ls="--", lw=1, alpha=0.8, zorder=1)
        ax.plot(g["lex"], g["mean"], color=color, lw=1.8, zorder=2)
        eq = g["p_equiv"] < 0.05
        ax.scatter(g["lex"][~eq], g["mean"][~eq], s=26, facecolor="white",
                   edgecolor=color, lw=1.4, zorder=3)
        ax.scatter(g["lex"][eq], g["mean"][eq], s=26, color=color, zorder=4)


def legend_cell(ax):
    ax.axis("off")
    handles = []
    for label, color in FUSIONS.values():
        handles.append(Line2D([], [], color=color, lw=1.8, label=label))
        handles.append(Line2D([], [], color=color, lw=1, ls="--", label=f"{label.split()[0]} completo"))
    handles += [Line2D([], [], ls="", marker="o", color="#555555", label="equivalente (TOST, −5%)"),
                Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="#555555",
                       label="non equivalente")]
    ax.legend(handles=handles, loc="center", frameon=False, fontsize=9)


def figure(df, ds, measure):
    sub = df[(df["dataset"] == ds) & (df["measure"] == measure)]
    if sub.empty:
        return
    ylabel, slug = MEASURES[measure]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True, sharey=True)
    axes = axes.ravel()
    for i, d in enumerate(LEVELS):
        ax = axes[i]
        panel(ax, sub[sub["dense"] == d])
        ax.set_title(f"TAS-B potato al {d}%", fontsize=10)
        ax.set_xticks(LEVELS)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        if i % 4 == 0:
            ax.set_ylabel(ylabel)
        if i >= 3:                       # riga in basso (e D40, sopra la cella della legenda)
            ax.set_xlabel("BM25 potato (%)")
            ax.xaxis.set_tick_params(labelbottom=True)
    legend_cell(axes[7])
    fig.suptitle(f"{DATASETS[ds]} — {ylabel} — TAS-B e BM25 potati con QualT5", fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{ds}_{slug}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("salvato:", OUT / f"{ds}_{slug}.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    for ds in DATASETS:
        for measure in MEASURES:
            figure(df, ds, measure)


if __name__ == "__main__":
    main()