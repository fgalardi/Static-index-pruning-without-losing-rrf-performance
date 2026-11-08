"""Figura dell'analisi rrf_contribution.py (sistemi completi, RRF alpha = 0.5 vs TAS-B).
Pannello 1: cascata della recall (rel >= 2) da TAS-B alla RRF: + rilevanti portati solo da BM25,
            - rilevanti di TAS-B esclusi dal taglio a 1000.
Pannello 2: composizione per rilevanza dei documenti entrati nei primi 10 della RRF
            e di quelli di TAS-B usciti dai primi 10.
Legge results/rrf_contribution/rrf_contribution.csv; salva .png e .pdf nella stessa cartella."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SRC = Path("results/rrf_contribution/rrf_contribution.csv")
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


def main():
    df = pd.read_csv(SRC).set_index("dataset").loc[list(NAMES)].reset_index()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.15, 1]})
    waterfall(a1, df)
    composition(a2, df)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"rrf_contribution.{ext}", dpi=200, bbox_inches="tight")
    print(f"Salvato {OUT / 'rrf_contribution.png'} (e .pdf)")


if __name__ == "__main__":
    main()