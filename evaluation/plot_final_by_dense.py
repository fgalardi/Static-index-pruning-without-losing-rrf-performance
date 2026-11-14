"""Figure finali MS MARCO viste "per denso": ogni grafico tiene fisso TAS-B al D% e mette sull'asse x
il pruning di BM25 (L%). Solo visualizzazione: legge i CSV gia' calcolati da final_pruning.py (RRF)
e final_pruning_wrrf.py (WRRF), non ricalcola nulla.
Figure: nDCG@10 su DL19+DL20 e MRR@10 su Dev small, per RRF e per WRRF (4 in tutto).
Due curve per grafico: TAS-B potato con QualT5 o con QDS (BM25 sempre potato con QualT5).
Output: results/final_pruning_by_dense/{rrf,wrrf}_{dl1920_ndcg10,devsmall_mrr10}.{png,pdf}
Lanciare dalla radice del repo:  python evaluation/plot_final_by_dense.py"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

LEVELS = (10, 20, 30, 40, 50, 60, 70)
SRC = {"rrf": Path("results/final_pruning"), "wrrf": Path("results/final_pruning_wrrf")}
OUT = Path("results/final_pruning_by_dense")
FIGURES = [("dl", "nDCG@10", "nDCG@10", "dl1920_ndcg10"),
           ("dev", "RR@10", "MRR@10", "devsmall_mrr10")]
TITLES = {("rrf", "dl"): "TREC DL19+DL20 (97 query)",
          ("rrf", "dev"): "MS MARCO Dev small (6980 query)",
          ("wrrf", "dl"): "TREC DL19+DL20 (97 query, α in validazione incrociata)",
          ("wrrf", "dev"): "MS MARCO Dev small (4980 query, α tarato su altre 2000)"}
METHODS = {"qt5": ("QualT5", "#2a78d6"), "qds": ("QDS", "#eb6834")}
FULL_COLOR = "#8a8a8a"


def by_dense(df):
    """righe di fusione con L e D espliciti: panel 'rrf_L{l}'/'wrrf_L{l}', x = D"""
    fus = df[df["panel"].str.match(r"^w?rrf_L\d+$")].copy()
    fus["L"] = fus["panel"].str.extract(r"_L(\d+)$")[0].astype(int)
    fus["D"] = fus["x"].astype(int)
    return fus


def draw(ax, sub, methods, xcol):
    ax.axhline(sub["mean_full"].iloc[0], color=FULL_COLOR, ls="--", lw=1, zorder=1)
    for meth in methods:
        g = sub[sub["method"] == meth].sort_values(xcol)
        color = METHODS[meth][1]
        ax.plot(g[xcol], g["mean"], color=color, lw=1.8, zorder=2)
        eq = g["p_equiv"] < 0.05
        ax.scatter(g[xcol][~eq], g["mean"][~eq], s=26, facecolor="white", edgecolor=color, lw=1.4, zorder=3)
        ax.scatter(g[xcol][eq], g["mean"][eq], s=26, color=color, zorder=4)
    ax.set_xticks(LEVELS)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def alpha_text(row, ev):
    if ev == "dl":
        return f"{row['alpha_tuned_on_dl19']:.1f}/{row['alpha_tuned_on_dl20']:.1f}"
    return f"{row['alpha_dev']:.1f}"


def alpha_table(ax, a_sub, meth, ev):
    """righe = TAS-B (D, fisso nel grafico), colonne = BM25 (L, asse x)"""
    ax.axis("off")
    a = a_sub[a_sub["method"] == meth]
    cells = [[alpha_text(a[(a["L"] == l) & (a["D"] == d)].iloc[0], ev) for l in LEVELS] for d in LEVELS]
    t = ax.table(cellText=cells, rowLabels=[f"D{d}" for d in LEVELS], colLabels=[f"L{l}" for l in LEVELS],
                 loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.scale(1, 1.25)
    ax.set_title(f"α per configurazione — TAS-B potato con {METHODS[meth][0]}", fontsize=10,
                 color=METHODS[meth][1])


def figure(fusion, ev, measure, ylabel, slug):
    df = pd.read_csv(SRC[fusion] / "all_tests.csv")
    df = df[(df["eval"] == ev) & (df["measure"] == measure)]
    fus = by_dense(df)
    wrrf = fusion == "wrrf"
    name = fusion.upper()
    if wrrf:
        al = pd.read_csv(SRC[fusion] / "alphas.csv")
        a_sub = al[(al["eval"] == ev) & (al["measure"] == measure)]
        full_a = alpha_text(a_sub[a_sub["config"] == "full"].iloc[0], ev)
        fig = plt.figure(figsize=(16.5, 11.5))
        gs = fig.add_gridspec(3, 10, height_ratios=[1, 1, 0.95], hspace=0.55, wspace=1.2)
        axes = [fig.add_subplot(gs[r, 2 * c:2 * c + 2]) for r in range(2) for c in range(5)]
    else:
        fig, axes = plt.subplots(2, 5, figsize=(16.5, 6.6))
        axes = axes.ravel()
    fus_axes = axes[:7]
    for ax, d in zip(fus_axes, LEVELS):
        draw(ax, fus[fus["D"] == d], METHODS, "L")
        ax.set_title(f"{name}, TAS-B potato al {d}%", fontsize=10)
        ax.set_xlabel("BM25 potato (%)")
    lo, hi = min(a.get_ylim()[0] for a in fus_axes), max(a.get_ylim()[1] for a in fus_axes)
    for ax in fus_axes:                                  # asse y condiviso solo fra i grafici di fusione
        ax.set_ylim(lo, hi)
    draw(axes[7], df[df["panel"] == "bm25"], ["qt5"], "x")
    axes[7].set_title("BM25 da solo", fontsize=10)
    axes[7].set_xlabel("BM25 potato (%)")
    draw(axes[8], df[df["panel"] == "tasb"], METHODS, "x")
    axes[8].set_title("TAS-B da solo", fontsize=10)
    axes[8].set_xlabel("TAS-B potato (%)")
    for i in (0, 5):
        axes[i].set_ylabel(ylabel)
    axes[9].axis("off")
    full_label = f"indice completo (WRRF: α = {full_a})" if wrrf else "indice completo"
    handles = [Line2D([], [], color=c, lw=1.8, label=f"TAS-B potato con {n}") for n, c in METHODS.values()]
    handles += [Line2D([], [], color=FULL_COLOR, ls="--", lw=1, label=full_label),
                Line2D([], [], ls="", marker="o", color="#555555", label="equivalente al completo (TOST, −5%)"),
                Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="#555555",
                       label="non equivalente")]
    axes[9].legend(handles=handles, loc="center", frameon=False, fontsize=9,
                   title="BM25 sempre potato con QualT5\n(asse x dei grafici di fusione)", title_fontsize=9)
    title = f"{TITLES[(fusion, ev)]} — {ylabel} — "
    if wrrf:
        for k, meth in enumerate(METHODS):
            alpha_table(fig.add_subplot(gs[2, 5 * k:5 * k + 5]), a_sub, meth, ev)
        note = ("celle: α tarato su DL19 / α tarato su DL20 (ogni dataset valutato con l'α dell'altro)"
                if ev == "dl" else "celle: α tarato sulle 2000 query di tuning di Dev small")
        fig.text(0.5, 0.025, note + "; righe = TAS-B, colonne = BM25; α = peso di BM25",
                 ha="center", fontsize=9, color="#555555")
        fig.suptitle(title + "WRRF per livello di TAS-B e sistemi singoli", fontsize=12, y=0.995)
    else:
        fig.suptitle(title + "RRF (α = 0.5) per livello di TAS-B e sistemi singoli", fontsize=12)
        fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{fusion}_{slug}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("salvato:", OUT / f"{fusion}_{slug}.png")


def main():
    for fusion in ("rrf", "wrrf"):
        for ev, measure, ylabel, slug in FIGURES:
            figure(fusion, ev, measure, ylabel, slug)


if __name__ == "__main__":
    main()