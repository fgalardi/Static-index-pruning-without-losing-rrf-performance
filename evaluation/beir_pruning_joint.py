"""BEIR (NFCorpus, FiQA), solo RRF (alpha = 0.5): QDS congiunto contro QDS indipendente.
  - indipendente: BM25 potato con QDS-BM25 (PISA) al L%, TAS-B potato con QDS-dense al D%
                  (run gia' esistenti: bm25_qdsbm25_{L}, dense_qds_{D});
  - congiunto   : maschere apprese insieme sulla RRF (train_qds_joint_rrf.py), una coppia per (L, D):
                  ~/qds-index-pruning/indices_{ds}_joint_rrf/sel_bm25_L{l}_D{d}.npy, sel_dense_L{l}_D{d}.npy.
Per ogni coppia: nDCG@10 e Recall@100 sul test nativo; TOST (-5%) contro la RRF completa;
t-test appaiato a due code congiunto vs indipendente.
Figure (una per dataset, solo nDCG@10): 7 grafici, BM25 potato al L%, asse x = TAS-B potato,
curve = indipendente e congiunto; pallino pieno = equivalente alla RRF completa;
asterisco = congiunto diverso dall'indipendente (t-test appaiato, p < 0.05).

Fase 0: per il congiunto, indici PISA potati FISICAMENTE (indexes_beir_pruning/{ds}/pisa_joint_L{l}_D{d})
        e run sul test (results/beir_pruning/{ds}/runs/test__{bm25,dense}_joint_L{l}_D{d}.pkl).
        Cio' che esiste e' riusato. Un dataset con l'addestramento non ancora completo viene saltato.
Fase 1: results/beir_pruning_joint/all_tests.csv (riusato; --recompute per rifarlo).
Fase 2: results/beir_pruning_joint/plots/rrf_{ds}_ndcg10.{png,pdf}.
Lanciare dalla radice del repo:  python -u evaluation/beir_pruning_joint.py"""
import sys
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beir_pruning import (load, Runs, runs_dir, perquery, fuse, p_equiv, exists, flex_path,
                          BM25Retriever, BiEncoderRetriever, LEVELS, DEPTH, DATASETS, FULL_COLOR,
                          QDS_ROOT, IDX)

OUT = Path("results/beir_pruning_joint")
CSV = OUT / "all_tests.csv"
COLORS = {"indep": ("QDS indipendente", "#eb6834"), "joint": ("QDS congiunto (RRF)", "#2e9e6a")}


def joint_dir(ds):
    return QDS_ROOT / f"indices_{ds}_joint_rrf"


def joint_ready(ds):
    d = joint_dir(ds)
    return all((d / f"sel_{k}_L{l}_D{dd}.npy").exists()
               for k in ("bm25", "dense") for l in LEVELS for dd in LEVELS)


def joint_keep(ds, kind, l, d, ids):
    return [str(ids[i]) for i in np.load(joint_dir(ds) / f"sel_{kind}_L{l}_D{d}.npy")]


# ---------------------------------------------------------------- fase 0: indici e run del congiunto
def make_joint_runs(ds):
    ids = json.loads((joint_dir(ds) / "corpus_ids.json").read_text())
    corpus_df, topics = load(ds, "test")[0], load(ds, "test")[1]
    assert set(map(str, ids)) == set(corpus_df["docno"]), f"{ds}: corpus_ids del congiunto diversi dal corpus"
    for l in LEVELS:
        for d in LEVELS:
            for kind in ("bm25", "dense"):
                out = runs_dir(ds) / f"test__{kind}_joint_L{l}_D{d}.pkl"
                if out.exists():
                    continue
                keep = joint_keep(ds, kind, l, d, ids)
                if kind == "bm25":
                    path = IDX / ds / f"pisa_joint_L{l}_D{d}"
                    if not exists(path):
                        BM25Retriever(path).build_index(corpus_df, kept_docnos=keep)
                    retr = BM25Retriever(path).retriever(DEPTH)
                else:
                    retr = BiEncoderRetriever(str(flex_path(ds)), kept_docnos=keep).retriever(DEPTH)
                run = retr(topics)[["qid", "docno", "score"]]
                tmp = out.with_suffix(".pkl.tmp")
                run.to_pickle(tmp)
                tmp.rename(out)
                del retr
                gc.collect()
        print(f"{ds}: run del congiunto pronte per L{l}", flush=True)


# ---------------------------------------------------------------- fase 1: test
def compute(datasets):
    rows = []
    for ds in datasets:
        q = load(ds, "test")[2]
        rt = Runs(ds, "test")
        ref = perquery(fuse(rt("bm25_full"), rt("dense_full"), 0.5), q)
        for l in LEVELS:
            for d in LEVELS:
                ind = perquery(fuse(rt(f"bm25_qdsbm25_{l}"), rt(f"dense_qds_{d}"), 0.5), q)
                jnt = perquery(fuse(rt(f"bm25_joint_L{l}_D{d}"), rt(f"dense_joint_L{l}_D{d}"), 0.5), q)
                for m in ref.columns:
                    diff = jnt[m] - ind[m]
                    p_pair = 1.0 if (diff == 0).all() else stats.ttest_rel(jnt[m], ind[m]).pvalue
                    for kind, s in (("indep", ind), ("joint", jnt)):
                        rows.append(dict(ds=ds, measure=m, method=kind, L=l, D=d, mean=s[m].mean(),
                                         mean_full=ref[m].mean(), p_equiv=p_equiv(ref[m], s[m]),
                                         p_joint_vs_indep=p_pair, n_test=len(q["qid"].unique())))
        print(f"{ds}: test fatti", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(CSV, index=False)
    print(f"Salvato {CSV}", flush=True)
    return df


# ---------------------------------------------------------------- fase 2: figure
def figure(df, ds, measure="nDCG@10", ylabel="nDCG@10", slug="ndcg10"):
    sub = df[(df["ds"] == ds) & (df["measure"] == measure)]
    if sub.empty:
        return
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.8))
    axes = axes.ravel()
    for ax, l in zip(axes[:7], LEVELS):
        g = sub[sub["L"] == l]
        ax.axhline(g["mean_full"].iloc[0], color=FULL_COLOR, ls="--", lw=1, zorder=1)
        for kind, (_, color) in COLORS.items():
            h = g[g["method"] == kind].sort_values("D")
            ax.plot(h["D"], h["mean"], color=color, lw=1.8, zorder=2)
            eq = h["p_equiv"] < 0.05
            ax.scatter(h["D"][~eq], h["mean"][~eq], s=26, facecolor="white", edgecolor=color, lw=1.4, zorder=3)
            ax.scatter(h["D"][eq], h["mean"][eq], s=26, color=color, zorder=4)
            if kind == "joint":
                for _, r in h[h["p_joint_vs_indep"] < 0.05].iterrows():
                    ax.annotate("*", (r["D"], r["mean"]), textcoords="offset points", xytext=(0, 5),
                                ha="center", fontsize=12, color=color)
        ax.set_title(f"RRF, BM25 potato al {l}%", fontsize=10)
        ax.set_xlabel("TAS-B potato (%)")
        ax.set_xticks(LEVELS)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    lo, hi = min(a.get_ylim()[0] for a in axes[:7]), max(a.get_ylim()[1] for a in axes[:7])
    for ax in axes[:7]:
        ax.set_ylim(lo, hi)
    for i in (0, 4):
        axes[i].set_ylabel(ylabel)
    axes[7].axis("off")
    handles = [Line2D([], [], color=c, lw=1.8, label=n) for n, c in COLORS.values()]
    handles += [Line2D([], [], color=FULL_COLOR, ls="--", lw=1, label="RRF completa"),
                Line2D([], [], ls="", marker="o", color="#555555", label="equivalente alla completa (TOST, −5%)"),
                Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="#555555",
                       label="non equivalente"),
                Line2D([], [], ls="", marker="$*$", markersize=9, color=COLORS["joint"][1],
                       label="congiunto ≠ indipendente\n(t-test appaiato, p < 0.05)")]
    axes[7].legend(handles=handles, loc="center", frameon=False, fontsize=9,
                   title="BM25 con QDS-BM25, TAS-B con QDS-dense:\naddestrati separatamente o insieme",
                   title_fontsize=9)
    n_test = int(sub["n_test"].iloc[0])
    fig.suptitle(f"{DATASETS[ds]} test ({n_test} query) — {ylabel} — RRF (α = 0.5): "
                 f"QDS congiunto vs indipendente", fontsize=12)
    fig.tight_layout()
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "plots" / f"rrf_{ds}_{slug}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("salvato:", OUT / "plots" / f"rrf_{ds}_{slug}.png", flush=True)


def main():
    if CSV.exists() and "--recompute" not in sys.argv:
        print(f"Uso i risultati gia' calcolati in {CSV}")
        df = pd.read_csv(CSV)
    else:
        ready = [ds for ds in DATASETS if joint_ready(ds)]
        for ds in DATASETS:
            if ds not in ready:
                print(f"{ds}: addestramento congiunto non completo, salto", flush=True)
        for ds in ready:
            make_joint_runs(ds)
        df = compute(ready)
    for ds in df["ds"].unique():
        figure(df, ds)
        figure(df, ds, measure="R@100", ylabel="Recall@100 (rel ≥ 1)", slug="recall100")


if __name__ == "__main__":
    main()