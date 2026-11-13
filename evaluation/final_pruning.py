"""Figure finali del pruning: RRF (alpha = 0.5) fra BM25 potato con QualT5 e TAS-B potato con
QualT5 o con QDS, piu' i due sistemi singoli. TOST (-5%) di ogni configurazione contro il proprio
completo (pallino pieno = equivalente).
Figure:  nDCG@10 e Recall@1000 (rel >= 2) su TREC DL19+DL20 unite (97 query)
         MRR@10 (media di RR@10, rel >= 1) su MS MARCO Dev small (6980 query)
Ogni figura: 7 grafici RRF (BM25 fisso al L%, asse x = TAS-B potato), BM25 da solo, TAS-B da solo.
Fase 1 (lenta, da lanciare con nohup): calcola tutto e salva results/final_pruning/all_tests.csv.
Fase 2: disegna le figure da quel CSV. Se il CSV esiste, la fase 1 viene saltata
(per ricalcolare: cancellare il CSV oppure lanciare con --recompute)."""
import sys
from pathlib import Path
import pandas as pd
import pyterrier as pt
import ir_measures
from pyterrier.measures import nDCG, R, RR
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid_evaluation_tost import fuse, p_equiv, LEVELS, RUNS

OUT = Path("results/final_pruning")
CSV = OUT / "all_tests.csv"
EVALS = {   # chiave -> (titolo, dataset delle run, irds, misure)
    "dl":  ("TREC DL19+DL20 (97 query)", ["dl19", "dl20"],
            {"dl19": "irds:msmarco-passage/trec-dl-2019/judged",
             "dl20": "irds:msmarco-passage/trec-dl-2020/judged"},
            [nDCG@10, R(rel=2)@1000]),
    "dev": ("MS MARCO Dev small (6980 query)", ["devsmall"],
            {"devsmall": "irds:msmarco-passage/dev/small"},
            [RR@10]),                                # qrels binari; media su query = MRR@10
}
FIGURES = [("dl", "nDCG@10", "nDCG@10", "dl1920_ndcg10"),
           ("dl", "R(rel=2)@1000", "Recall@1000 (rel ≥ 2)", "dl1920_recall1000"),
           ("dev", "RR@10", "MRR@10", "devsmall_mrr10")]
METHODS = {"qt5": ("QualT5", "#2a78d6"), "qds": ("QDS", "#eb6834")}
FULL_COLOR = "#8a8a8a"


# ---------------------------------------------------------------- fase 1: calcolo
def perquery(run, qrels, measures):
    r = run.rename(columns={"qid": "query_id", "docno": "doc_id"})[["query_id", "doc_id", "score"]]
    q = qrels.rename(columns={"qid": "query_id", "docno": "doc_id", "label": "relevance"})
    rows = [(x.query_id, str(x.measure), x.value) for x in ir_measures.iter_calc(measures, q, r)]
    df = pd.DataFrame(rows, columns=["qid", "measure", "value"]).pivot(index="qid", columns="measure", values="value")
    return df.reindex(sorted(qrels["qid"].unique()), columns=[str(m) for m in measures]).fillna(0.0)


def compute():
    rows = []
    for ev, (_, dss, irds, measures) in EVALS.items():
        qrels = {ds: pt.get_dataset(irds[ds]).get_qrels() for ds in dss}
        cache = {}

        def run(ds, name):
            if (ds, name) not in cache:
                path = RUNS / f"{ds}__{name}.pkl"
                if not path.exists():
                    sys.exit(f"Run mancante: {path}")
                cache[(ds, name)] = pd.read_pickle(path)[["qid", "docno", "score"]]
            return cache[(ds, name)]

        def evaluate(make_run):
            """metriche per query, unendo i dataset (qid prefissati col dataset)"""
            return pd.concat([perquery(make_run(ds), qrels[ds], measures)
                              .rename(index=lambda q, ds=ds: f"{ds}_{q}") for ds in dss])

        def add(ref, pq, **keys):
            for m in ref.columns:
                rows.append({"eval": ev, "measure": m, **keys, "mean": pq[m].mean(),
                             "mean_full": ref[m].mean(), "p_equiv": p_equiv(ref[m], pq[m])})

        # sistemi singoli
        ref_bm25 = evaluate(lambda ds: run(ds, "bm25_full"))
        ref_tasb = evaluate(lambda ds: run(ds, "dense_full"))
        for p in LEVELS:
            add(ref_bm25, evaluate(lambda ds: run(ds, f"bm25_qt5_{p}")), panel="bm25", method="qt5", x=p)
            for meth in METHODS:
                add(ref_tasb, evaluate(lambda ds: run(ds, f"dense_{meth}_{p}")), panel="tasb", method=meth, x=p)
        print(f"{ev}: sistemi singoli fatti")

        # RRF
        ref_rrf = evaluate(lambda ds: fuse(run(ds, "bm25_full"), run(ds, "dense_full"), 0.5))
        for l in LEVELS:
            for d in LEVELS:
                for meth in METHODS:
                    pq = evaluate(lambda ds: fuse(run(ds, f"bm25_qt5_{l}"), run(ds, f"dense_{meth}_{d}"), 0.5))
                    add(ref_rrf, pq, panel=f"rrf_L{l}", method=meth, x=d)
            print(f"{ev}: RRF con BM25 al {l}% fatta")
        del cache
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV, index=False)
    print(f"Salvato {CSV}")
    return df


# ---------------------------------------------------------------- fase 2: figure
def draw(ax, sub, methods):
    full = sub["mean_full"].iloc[0]
    ax.axhline(full, color=FULL_COLOR, ls="--", lw=1, zorder=1)
    for meth in methods:
        g = sub[sub["method"] == meth].sort_values("x")
        color = METHODS[meth][1]
        ax.plot(g["x"], g["mean"], color=color, lw=1.8, zorder=2)
        eq = g["p_equiv"] < 0.05
        ax.scatter(g["x"][~eq], g["mean"][~eq], s=26, facecolor="white", edgecolor=color, lw=1.4, zorder=3)
        ax.scatter(g["x"][eq], g["mean"][eq], s=26, color=color, zorder=4)
    ax.set_xticks(LEVELS)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def figure(df, ev, measure, ylabel, slug):
    sub = df[(df["eval"] == ev) & (df["measure"] == measure)]
    fig, axes = plt.subplots(2, 5, figsize=(16.5, 6.6))
    axes = axes.ravel()
    rrf_axes = axes[:7]
    for ax, l in zip(rrf_axes, LEVELS):
        draw(ax, sub[sub["panel"] == f"rrf_L{l}"], METHODS)
        ax.set_title(f"RRF, BM25 potato al {l}%", fontsize=10)
        ax.set_xlabel("TAS-B potato (%)")
    lo = min(a.get_ylim()[0] for a in rrf_axes)
    hi = max(a.get_ylim()[1] for a in rrf_axes)
    for ax in rrf_axes:                                  # asse y condiviso solo fra i grafici RRF
        ax.set_ylim(lo, hi)
    draw(axes[7], sub[sub["panel"] == "bm25"], ["qt5"])
    axes[7].set_title("BM25 da solo", fontsize=10)
    axes[7].set_xlabel("BM25 potato (%)")
    draw(axes[8], sub[sub["panel"] == "tasb"], METHODS)
    axes[8].set_title("TAS-B da solo", fontsize=10)
    axes[8].set_xlabel("TAS-B potato (%)")
    for i in (0, 5):
        axes[i].set_ylabel(ylabel)
    axes[9].axis("off")
    handles = [Line2D([], [], color=c, lw=1.8, label=f"pruning con {n}") for n, c in METHODS.values()]
    handles += [Line2D([], [], color=FULL_COLOR, ls="--", lw=1, label="indice completo"),
                Line2D([], [], ls="", marker="o", color="#555555", label="equivalente al completo (TOST, −5%)"),
                Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="#555555",
                       label="non equivalente")]
    axes[9].legend(handles=handles, loc="center", frameon=False, fontsize=9,
                   title="BM25 sempre potato con QualT5;\nTAS-B potato con:", title_fontsize=9)
    fig.suptitle(f"{EVALS[ev][0]} — {ylabel} — RRF (α = 0.5) e sistemi singoli", fontsize=12)
    fig.tight_layout()
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "plots" / f"{slug}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("salvato:", OUT / "plots" / f"{slug}.png")


def main():
    if CSV.exists() and "--recompute" not in sys.argv:
        print(f"Uso i risultati gia' calcolati in {CSV}")
        df = pd.read_csv(CSV)
    else:
        df = compute()
    for ev, measure, ylabel, slug in FIGURES:
        figure(df, ev, measure, ylabel, slug)


if __name__ == "__main__":
    main()