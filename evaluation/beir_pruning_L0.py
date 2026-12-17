"""BEIR (NFCorpus, FiQA), nDCG@10: fusione con BM25 NON potato e TAS-B potato dal 10 al 70%
(con QualT5-base zero-shot o con QDS-dense). Serve a isolare l'effetto del pruning del denso,
togliendo il pruning lessicale con QualT5 (fuori dominio su BEIR).
Nessun retrieval nuovo: usa le run gia' salvate da beir_pruning.py in results/beir_pruning/{ds}/runs/
(bm25_full, dense_full, dense_qt5_{d}, dense_qds_{d}, su dev e test).
  RRF : alpha = 0.5.
  WRRF: alpha tarato sul dev nativo per nDCG@10 (griglia 0.1..0.9; a parita' il piu' vicino a 0.5),
        valutato sul test; anche la WRRF completa e' tarata cosi'.
TOST (-5%) di ogni configurazione contro la propria fusione completa (BM25 completo + TAS-B completo);
TAS-B da solo contro TAS-B completo.
Figure (stessa cartella results/beir_pruning_L0/):
  rrf_ndcg10   : FiQA RRF | FiQA TAS-B da solo / NFCorpus RRF | NFCorpus TAS-B da solo
  wrrf_ndcg10  : idem con la WRRF, piu' la tabella degli alpha sotto ogni grafico WRRF
Linee tratteggiate: grigia = fusione completa (o TAS-B completo), nera punteggiata = BM25 completo da solo.
I risultati sono salvati in all_tests.csv e alphas.csv e riusati (--recompute per rifarli).
Lanciare dalla radice del repo:  python -u evaluation/beir_pruning_L0.py"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beir_pruning import (load, Runs, perquery, best_alpha, fuse, p_equiv,
                          LEVELS, ALPHAS, DATASETS, METHODS, FULL_COLOR)

OUT = Path("results/beir_pruning_L0")
CSV, ALPHA_CSV = OUT / "all_tests.csv", OUT / "alphas.csv"
M = "nDCG@10"
BM25_COLOR = "#222222"


# ---------------------------------------------------------------- calcolo
def compute():
    rows, alpha_rows = [], []
    for ds in DATASETS:
        q_dev, q_test = load(ds, "dev")[2], load(ds, "test")[2]
        rd, rt = Runs(ds, "dev"), Runs(ds, "test")
        n_test = q_test["qid"].nunique()
        bm25 = perquery(rt("bm25_full"), q_test)[M]
        tasb = perquery(rt("dense_full"), q_test)[M]

        def add(fusion, ref, s, meth, d, alpha=None):
            rows.append(dict(ds=ds, fusion=fusion, method=meth, x=d, mean=s.mean(), mean_full=ref.mean(),
                             p_equiv=p_equiv(ref, s), bm25_full=bm25.mean(), alpha=alpha, n_test=n_test))

        # TAS-B da solo
        for meth in METHODS:
            for d in LEVELS:
                add("tasb", tasb, perquery(rt(f"dense_{meth}_{d}"), q_test)[M], meth, d)

        # RRF, BM25 completo
        ref = perquery(fuse(rt("bm25_full"), rt("dense_full"), 0.5), q_test)[M]
        for meth in METHODS:
            for d in LEVELS:
                add("rrf", ref, perquery(fuse(rt("bm25_full"), rt(f"dense_{meth}_{d}"), 0.5), q_test)[M], meth, d)

        # WRRF, BM25 completo: alpha tarato sul dev, valutato sul test
        def wrrf(dense):
            a = best_alpha({a: perquery(fuse(rd("bm25_full"), rd(dense), a), q_dev)[M].mean() for a in ALPHAS})
            return a, perquery(fuse(rt("bm25_full"), rt(dense), a), q_test)[M]

        a_full, ref = wrrf("dense_full")
        alpha_rows.append(dict(ds=ds, method="full", D=0, alpha=a_full))
        for meth in METHODS:
            for d in LEVELS:
                a, s = wrrf(f"dense_{meth}_{d}")
                alpha_rows.append(dict(ds=ds, method=meth, D=d, alpha=a))
                add("wrrf", ref, s, meth, d, alpha=a)
        print(f"{ds}: fatto (BM25 completo {bm25.mean():.4f}, TAS-B completo {tasb.mean():.4f}, "
              f"WRRF completa alpha={a_full})", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df, al = pd.DataFrame(rows), pd.DataFrame(alpha_rows)
    df.to_csv(CSV, index=False)
    al.to_csv(ALPHA_CSV, index=False)
    print(f"Salvati {CSV} e {ALPHA_CSV}", flush=True)
    return df, al


# ---------------------------------------------------------------- figure
def draw(ax, sub, show_bm25):
    ax.axhline(sub["mean_full"].iloc[0], color=FULL_COLOR, ls="--", lw=1, zorder=1)
    if show_bm25:
        ax.axhline(sub["bm25_full"].iloc[0], color=BM25_COLOR, ls=":", lw=1.2, zorder=1)
    for meth in METHODS:
        g = sub[sub["method"] == meth].sort_values("x")
        color = METHODS[meth][1]
        ax.plot(g["x"], g["mean"], color=color, lw=1.8, zorder=2)
        eq = g["p_equiv"] < 0.05
        ax.scatter(g["x"][~eq], g["mean"][~eq], s=26, facecolor="white", edgecolor=color, lw=1.4, zorder=3)
        ax.scatter(g["x"][eq], g["mean"][eq], s=26, color=color, zorder=4)
    ax.set_xticks(LEVELS)
    ax.set_xlabel("TAS-B potato (%)")
    ax.set_ylabel("nDCG@10")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def alpha_table(ax, al, ds):
    ax.axis("off")
    a = al[al["ds"] == ds]
    cells = [[f"{a[(a['method'] == m) & (a['D'] == d)]['alpha'].iloc[0]:.1f}" for d in LEVELS] for m in METHODS]
    t = ax.table(cellText=cells, rowLabels=[METHODS[m][0] for m in METHODS],
                 colLabels=[f"D{d}" for d in LEVELS], loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.scale(1, 1.2)
    for k, m in enumerate(METHODS):
        t[(k + 1, -1)].get_text().set_color(METHODS[m][1])
    full_a = a[a["method"] == "full"]["alpha"].iloc[0]
    ax.set_title(f"α tarato sul dev (peso di BM25); WRRF completa: α = {full_a:.1f}", fontsize=9, color="#555555")


def figure(df, al, fusion):
    wrrf = fusion == "wrrf"
    name = fusion.upper()
    if wrrf:
        fig = plt.figure(figsize=(12, 10.5))
        gs = fig.add_gridspec(4, 2, height_ratios=[1, 0.32, 1, 0.32], hspace=0.55, wspace=0.25)
        rows_ = [0, 2]
    else:
        fig = plt.figure(figsize=(12, 8))
        gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.25)
        rows_ = [0, 1]
    for r, ds in zip(rows_, ["fiqa", "nfcorpus"]):            # FiQA sopra, NFCorpus sotto
        sub = df[df["ds"] == ds]
        n_test = int(sub["n_test"].iloc[0])
        ax_f = fig.add_subplot(gs[r, 0])
        draw(ax_f, sub[sub["fusion"] == fusion], show_bm25=True)
        ax_f.set_title(f"{DATASETS[ds]} ({n_test} query) — {name}, BM25 non potato", fontsize=10)
        ax_t = fig.add_subplot(gs[r, 1])
        draw(ax_t, sub[sub["fusion"] == "tasb"], show_bm25=False)
        ax_t.set_title(f"{DATASETS[ds]} — TAS-B da solo", fontsize=10)
        if wrrf:
            alpha_table(fig.add_subplot(gs[r + 1, 0]), al, ds)
    full_label = "fusione completa (TAS-B completo) / TAS-B completo"
    handles = [Line2D([], [], color=c, lw=1.8, label=f"TAS-B potato con {n}") for n, c in METHODS.values()]
    handles += [Line2D([], [], color=FULL_COLOR, ls="--", lw=1, label=full_label),
                Line2D([], [], color=BM25_COLOR, ls=":", lw=1.2, label="BM25 completo da solo"),
                Line2D([], [], ls="", marker="o", color="#555555", label="equivalente al completo (TOST, −5%)"),
                Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="#555555",
                       label="non equivalente")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.02 if not wrrf else 0.0))
    what = "α = 0.5" if not wrrf else "α tarato sul dev"
    fig.suptitle(f"BEIR test — nDCG@10 — {name} ({what}) con BM25 non potato e TAS-B potato", fontsize=12)
    fig.subplots_adjust(bottom=0.12 if not wrrf else 0.09, top=0.92)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{fusion}_ndcg10.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("salvato:", OUT / f"{fusion}_ndcg10.png", flush=True)


def main():
    if CSV.exists() and ALPHA_CSV.exists() and "--recompute" not in sys.argv:
        print(f"Uso i risultati gia' calcolati in {OUT}")
        df, al = pd.read_csv(CSV), pd.read_csv(ALPHA_CSV)
    else:
        df, al = compute()
    for fusion in ("rrf", "wrrf"):
        figure(df, al, fusion)


if __name__ == "__main__":
    main()