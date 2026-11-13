"""Figura dell'analisi rrf_contribution.py (sistemi completi, RRF alpha = 0.5 vs TAS-B).
Pannello 1: cascata della recall (rel >= 2) da TAS-B alla RRF: + rilevanti portati solo da BM25,
            - rilevanti di TAS-B esclusi dal taglio a 1000.
Pannello 2: composizione per rilevanza dei documenti entrati nei primi 10 della RRF
            e di quelli di TAS-B usciti dai primi 10.
Pannello 3 (un grafico per dataset): posizione in TAS-B vs posizione in BM25 di ogni documento
            entrato / uscito; pieno = rel >= 2.
Legge results/rrf_contribution/rrf_contribution.csv e top10_docs.csv;
salva rrf_contribution.png e .pdf nella stessa cartella."""
import numpy as np
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SRC = Path("results/rrf_contribution/rrf_contribution.csv")
DOCS = SRC.parent / "top10_docs.csv"
ABSENT = 6000                                       # posizione disegnata per "assente dai primi 1000"
OUT = SRC.parent
NAMES = {"dl19": "TREC DL19", "dl20": "TREC DL20", "dlhard": "TREC DL-Hard"}
C = {"tasb": "#3a9c5a", "rrf": "#2a78d6", "gain": "#8fc1ea", "loss": "#e0605a",
     "rel2": "#2a78d6", "rel1": "#9ecae1", "rel0": "#c8c8c8", "unj": "#ffffff"}


def waterfall(ax, df):
    width, step, gap = 0.18, 0.2, 1.0
    for i, r in enumerate(df.itertuples()):
        x0 = i * gap
        t, g, l, f = r.rel_tasb / r.n_rel, r.gained / r.n_rel, r.lost / r.n_rel, r.rel_rrf / r.n_rel
        xs = [x0 + k * step for k in range(4)]
        ax.bar(xs[0], t, width, color=C["tasb"])
        ax.bar(xs[1], g, width, bottom=t, color=C["gain"])
        ax.bar(xs[2], l, width, bottom=t + g - l, color=C["loss"])
        ax.bar(xs[3], f, width, color=C["rrf"])
        for a, b, y in ((xs[0], xs[1], t), (xs[1], xs[2], t + g), (xs[2], xs[3], f)):  # connettori
            ax.plot([a + width / 2, b - width / 2], [y, y], color="#777777", lw=0.8, ls=":")
        ax.text(xs[0], t + 0.004, f"{t:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(xs[1], t + g + 0.004, f"+{g:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(xs[2], t + g - l - 0.004, f"−{l:.3f}", ha="center", va="top", fontsize=8)
        ax.text(xs[3], f + 0.004, f"{f:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.text(x0 + 1.5 * step, 0.635, NAMES[r.dataset], ha="center", va="top", fontsize=9)
    ax.set_ylim(0.65, 0.86)
    ax.set_xticks([])
    ax.set_ylabel("Rilevanti (rel ≥ 2) nei primi 1000 / rilevanti totali")
    ax.set_title("Recall: da TAS-B alla RRF", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.legend(handles=[Patch(color=C["tasb"], label="TAS-B"),
                       Patch(color=C["gain"], label="+ rilevanti portati solo da BM25"),
                       Patch(color=C["loss"], label="− rilevanti di TAS-B esclusi dal taglio a 1000"),
                       Patch(color=C["rrf"], label="RRF (α = 0.5)")],
              loc="upper right", frameon=False, fontsize=8)
    ax.text(0, 1.0, "asse y da 0,65", transform=ax.transAxes, fontsize=7, color="#777777", va="bottom")


def composition(ax, df):
    width, gap = 0.35, 1.0
    for i, r in enumerate(df.itertuples()):
        for j, grp in enumerate(("entered", "exited")):
            rel2 = getattr(r, f"{grp}_frac_rel2")
            rel1 = getattr(r, f"{grp}_frac_rel1") - rel2
            unj = getattr(r, f"{grp}_frac_unjudged")
            rel0 = 1 - rel2 - rel1 - unj
            x = i * gap + (j - 0.5) * (width + 0.04)
            bottom = 0
            for val, key, hatch in ((rel2, "rel2", None), (rel1, "rel1", None),
                                    (rel0, "rel0", None), (unj, "unj", "///")):
                ax.bar(x, val, width, bottom=bottom, color=C[key], hatch=hatch,
                       edgecolor="#9a9a9a" if key == "unj" else "white", lw=0.6)
                bottom += val
            ax.text(x, 1.02, f"{getattr(r, f'{grp}_mean_label'):.2f}", ha="center", va="bottom", fontsize=8)
            ax.text(x, -0.03, "Entrati" if grp == "entered" else "Usciti", ha="center", va="top", fontsize=8)
        ax.text(i * gap, -0.11, NAMES[r.dataset], ha="center", va="top", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_xlim(-0.6, (len(df) - 1) * gap + 0.6)
    ax.set_xticks([])
    ax.set_ylabel("Quota dei documenti")
    ax.set_title("Primi 10: documenti entrati con la RRF vs usciti da TAS-B\n"
                 "(sopra ogni barra: etichetta media)", fontsize=11)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.legend(handles=[Patch(color=C["rel2"], label="rel ≥ 2"),
                       Patch(color=C["rel1"], label="rel = 1"),
                       Patch(color=C["rel0"], label="giudicato non rilevante"),
                       Patch(facecolor=C["unj"], edgecolor="#9a9a9a", hatch="///", label="non giudicato")],
              loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False, fontsize=8)


def ranks(ax, docs, ds, rng):
    sub = docs[docs["dataset"] == ds]
    for grp, color, marker, name in (("exited", C["loss"], "^", "Usciti (primi 10 di TAS-B)"),
                                     ("entered", C["rrf"], "o", "Entrati (primi 10 della RRF)")):
        g = sub[sub["group"] == grp]
        x = g["rank_tasb"].fillna(ABSENT).to_numpy(float) * rng.uniform(0.92, 1.08, len(g))  # jitter
        y = g["rank_bm25"].fillna(ABSENT).to_numpy(float) * rng.uniform(0.92, 1.08, len(g))
        rel = g["label"].fillna(0).to_numpy() >= 2
        ax.scatter(x[rel], y[rel], s=18, color=color, marker=marker, alpha=0.7, lw=0, label=name)
        ax.scatter(x[~rel], y[~rel], s=18, facecolor="none", edgecolor=color, marker=marker,
                   alpha=0.7, lw=0.9)
    for v in (10.5,):
        ax.axvline(v, color="#777777", ls="--", lw=0.8)
        ax.axhline(v, color="#777777", ls="--", lw=0.8)
    ticks, labels = [1, 10, 100, 1000, ABSENT], ["1", "10", "100", "1000", "assente"]
    for setter_scale, setter_ticks, setter_lim in ((ax.set_xscale, ax.set_xticks, ax.set_xlim),
                                                   (ax.set_yscale, ax.set_yticks, ax.set_ylim)):
        setter_scale("log")
        setter_ticks(ticks, labels)
        setter_lim(0.8, ABSENT * 1.3)
    ax.minorticks_off()
    ax.invert_yaxis()                                 # posizione 1 di BM25 in alto
    ax.set_xlabel("Posizione in TAS-B")
    ax.set_ylabel("Posizione in BM25")
    ax.set_title(NAMES[ds], fontsize=10)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    df = pd.read_csv(SRC).set_index("dataset").loc[list(NAMES)].reset_index()
    docs = pd.read_csv(DOCS)
    fig = plt.figure(figsize=(13, 10))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 0.9], hspace=0.45, wspace=0.9)
    a1, a2 = fig.add_subplot(gs[0, :3]), fig.add_subplot(gs[0, 3:])
    waterfall(a1, df)
    composition(a2, df)
    rng = np.random.default_rng(0)
    axes3 = [fig.add_subplot(gs[1, 2 * i:2 * i + 2]) for i in range(len(NAMES))]
    for ax, ds in zip(axes3, NAMES):
        ranks(ax, docs, ds, rng)
    h, l = axes3[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], ls="", marker="o", markerfacecolor="#555555", markeredgecolor="#555555"),
          plt.Line2D([], [], ls="", marker="o", markerfacecolor="none", markeredgecolor="#555555")]
    l += ["pieno: rel ≥ 2", "vuoto: rel < 2 o non giudicato"]
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.text(0.5, 0.455, "Dove stanno, nelle due liste, i documenti entrati e usciti dai primi 10 "
             "(linee tratteggiate: posizione 10)", ha="center", fontsize=11)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"rrf_contribution.{ext}", dpi=200, bbox_inches="tight")
    print(f"Salvato {OUT / 'rrf_contribution.png'} (e .pdf)")


if __name__ == "__main__":
    main()