"""BEIR (NFCorpus, FiQA): come beir_pruning.py, ma BM25 e' potato con QDS-BM25 (QDS addestrato con
BM25 di PyTerrier-PISA, maschere in ~/qds-index-pruning/indices_{ds}_bm25_pisa/) invece che con QualT5.
TAS-B resta potato con QualT5-base zero-shot o con QDS-dense (TAS-B), come prima.

Metriche sul test nativo: nDCG@10 e Recall@100 (rel >= 1). TOST (-5%) contro il proprio completo.
  RRF : alpha = 0.5.   WRRF: alpha per configurazione e metrica, tarato sul dev nativo.
Figure (8): {rrf, wrrf} x {nfcorpus, fiqa} x {nDCG@10, Recall@100}, 9 grafici ciascuna:
  7 fusioni (BM25 potato con QDS-BM25 al L%, asse x = TAS-B potato, curve = metodo su TAS-B),
  BM25 da solo (curve = metodo su BM25: QualT5 e QDS-BM25), TAS-B da solo (QualT5 e QDS-dense).
  Le figure WRRF hanno sotto le tabelle 7x7 degli alpha.

Fase 0: indici PISA potati FISICAMENTE con QDS-BM25 (indexes_beir_pruning/{ds}/pisa_qdsbm25_{p}) e run
        BM25 su dev e test (results/beir_pruning/{ds}/runs/{split}__bm25_qdsbm25_{p}.pkl: file nuovi,
        accanto alle run gia' esistenti, che vengono riusate). Cio' che esiste e' riusato.
Fase 1: test e alpha -> results/beir_pruning_qdsbm25/all_tests.csv e alphas.csv (--recompute per rifarli).
Fase 2: figure in results/beir_pruning_qdsbm25/plots/.
Lanciare dalla radice del repo:  python -u evaluation/beir_pruning_qdsbm25.py"""
import sys
import gc
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beir_pruning import (load, keep, Runs, runs_dir, perquery, best_alpha, fuse, p_equiv, exists, draw,
                          alpha_table, qds_keep, BM25Retriever, LEVELS, ALPHAS, DEPTH, MLABEL, METHODS,
                          FULL_COLOR, DATASETS, QDS_ROOT, IDX)

OUT = Path("results/beir_pruning_qdsbm25")
CSV, ALPHA_CSV = OUT / "all_tests.csv", OUT / "alphas.csv"


def bm25qds_dir(ds):
    return QDS_ROOT / f"indices_{ds}_bm25_pisa"


_KEEP = {}


def keep_bm25qds(ds, p):
    if (ds, p) not in _KEEP:
        _KEEP[(ds, p)] = [str(x) for x in qds_keep(p / 100, indices_dir=bm25qds_dir(ds))]
    return _KEEP[(ds, p)]


def pisa_qdsbm25_path(ds, p):
    return IDX / ds / f"pisa_qdsbm25_{p}"


# ---------------------------------------------------------------- fase 0: controlli, indici, run
def check_masks(ds):
    docnos = set(load(ds, "test")[0]["docno"])
    for p in LEVELS:
        k = keep_bm25qds(ds, p)
        assert len(k) == len(set(k)), f"{ds} {p}%: duplicati nella maschera QDS-BM25"
        assert set(k) <= docnos, f"{ds} {p}%: docno QDS-BM25 non presenti nel corpus"
        assert len(k) == len(keep(ds, "qds", p)), f"{ds} {p}%: dimensione diversa da QDS-dense"
    print(f"{ds}: maschere QDS-BM25 ok (al 70% tenuti {len(keep_bm25qds(ds, 70))})", flush=True)


def build_indexes_and_runs(ds):
    corpus_df = load(ds, "test")[0]
    for p in LEVELS:
        path = pisa_qdsbm25_path(ds, p)
        if not exists(path):
            BM25Retriever(path).build_index(corpus_df, kept_docnos=keep_bm25qds(ds, p))
            print(f"{ds}: indice PISA QDS-BM25 {p}% creato", flush=True)
        name = f"bm25_qdsbm25_{p}"
        missing = [s for s in ("dev", "test") if not (runs_dir(ds) / f"{s}__{name}.pkl").exists()]
        if missing:
            retr = BM25Retriever(path).retriever(DEPTH)
            for split in missing:
                run = retr(load(ds, split)[1])[["qid", "docno", "score"]]
                tmp = runs_dir(ds) / f"{split}__{name}.pkl.tmp"
                run.to_pickle(tmp)
                tmp.rename(runs_dir(ds) / f"{split}__{name}.pkl")
                print(f"{ds}: run salvata {split}__{name}", flush=True)
            del retr
            gc.collect()


# ---------------------------------------------------------------- fase 1: test e alpha
def configs():
    """(nome, metodo su TAS-B, L, D, run BM25, run TAS-B); il completo ha metodo/L/D = None"""
    out = [("full", None, None, None, "bm25_full", "dense_full")]
    for meth in METHODS:
        for l in LEVELS:
            for d in LEVELS:
                out.append((f"{meth}_L{l}_D{d}", meth, l, d, f"bm25_qdsbm25_{l}", f"dense_{meth}_{d}"))
    return out


def compute_ds(ds, rows, alpha_rows):
    q_dev, q_test = load(ds, "dev")[2], load(ds, "test")[2]
    n_dev, n_test = q_dev["qid"].nunique(), q_test["qid"].nunique()
    rd, rt = Runs(ds, "dev"), Runs(ds, "test")
    measures = list(MLABEL)

    def add(fusion, ref, pq, **keys):
        for m in measures:
            rows.append({"ds": ds, "fusion": fusion, "measure": m, **keys, "mean": pq[m].mean(),
                         "mean_full": ref[m].mean(), "p_equiv": p_equiv(ref[m], pq[m]),
                         "n_test": n_test, "n_dev": n_dev})

    # sistemi singoli. Nel pannello BM25 "method" = metodo su BM25 (qt5 = QualT5, qds = QDS-BM25)
    ref_b, ref_t = perquery(rt("bm25_full"), q_test), perquery(rt("dense_full"), q_test)
    for p in LEVELS:
        add("single", ref_b, perquery(rt(f"bm25_qt5_{p}"), q_test), panel="bm25", method="qt5", x=p)
        add("single", ref_b, perquery(rt(f"bm25_qdsbm25_{p}"), q_test), panel="bm25", method="qds", x=p)
        for meth in METHODS:
            add("single", ref_t, perquery(rt(f"dense_{meth}_{p}"), q_test), panel="tasb", method=meth, x=p)
    print(f"{ds}: sistemi singoli fatti", flush=True)

    # RRF
    ref_r = perquery(fuse(rt("bm25_full"), rt("dense_full"), 0.5), q_test)
    for _, meth, l, d, bm, de in configs()[1:]:
        add("rrf", ref_r, perquery(fuse(rt(bm), rt(de), 0.5), q_test), panel=f"fus_L{l}", method=meth, x=d)
    print(f"{ds}: RRF fatta", flush=True)

    # WRRF
    ev = {}
    for i, (name, meth, l, d, bm, de) in enumerate(configs()):
        dev_pq = {a: perquery(fuse(rd(bm), rd(de), a), q_dev) for a in ALPHAS}
        chosen = {m: best_alpha({a: dev_pq[a][m].mean() for a in ALPHAS}) for m in measures}
        test_pq = {a: perquery(fuse(rt(bm), rt(de), a), q_test) for a in set(chosen.values())}
        ev[name] = {m: test_pq[chosen[m]][m] for m in measures}
        for m in measures:
            alpha_rows.append(dict(ds=ds, measure=m, config=name, method=meth, L=l, D=d, alpha=chosen[m]))
        if i % 14 == 0:
            print(f"{ds}: WRRF {i + 1}/{len(configs())} configurazioni", flush=True)
    for name, meth, l, d, _, _ in configs()[1:]:
        for m in measures:
            ref, s = ev["full"][m], ev[name][m]
            rows.append({"ds": ds, "fusion": "wrrf", "measure": m, "panel": f"fus_L{l}", "method": meth, "x": d,
                         "mean": s.mean(), "mean_full": ref.mean(), "p_equiv": p_equiv(ref, s),
                         "n_test": n_test, "n_dev": n_dev})
    print(f"{ds}: WRRF fatta", flush=True)


def compute():
    rows, alpha_rows = [], []
    for ds in DATASETS:
        compute_ds(ds, rows, alpha_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df, al = pd.DataFrame(rows), pd.DataFrame(alpha_rows)
    df.to_csv(CSV, index=False)
    al.to_csv(ALPHA_CSV, index=False)
    print(f"Salvati {CSV} e {ALPHA_CSV}", flush=True)
    return df, al


# ---------------------------------------------------------------- fase 2: figure
def figure(df, al, fusion, ds, measure):
    ylabel, mslug = MLABEL[measure]
    single = df[(df["ds"] == ds) & (df["measure"] == measure) & (df["fusion"] == "single")]
    fus = df[(df["ds"] == ds) & (df["measure"] == measure) & (df["fusion"] == fusion)]
    n_test, n_dev = int(fus["n_test"].iloc[0]), int(fus["n_dev"].iloc[0])
    wrrf = fusion == "wrrf"
    if wrrf:
        a_sub = al[(al["ds"] == ds) & (al["measure"] == measure)]
        full_a = a_sub[a_sub["config"] == "full"]["alpha"].iloc[0]
        fig = plt.figure(figsize=(16.5, 11.5))
        gs = fig.add_gridspec(3, 10, height_ratios=[1, 1, 0.95], hspace=0.55, wspace=1.2)
        axes = [fig.add_subplot(gs[r, 2 * c:2 * c + 2]) for r in range(2) for c in range(5)]
    else:
        fig, axes = plt.subplots(2, 5, figsize=(16.5, 6.6))
        axes = axes.ravel()
    name = fusion.upper()
    fus_axes = axes[:7]
    for ax, l in zip(fus_axes, LEVELS):
        draw(ax, fus[fus["panel"] == f"fus_L{l}"], METHODS)
        ax.set_title(f"{name}, BM25 potato al {l}%", fontsize=10)
        ax.set_xlabel("TAS-B potato (%)")
    lo, hi = min(a.get_ylim()[0] for a in fus_axes), max(a.get_ylim()[1] for a in fus_axes)
    for ax in fus_axes:
        ax.set_ylim(lo, hi)
    draw(axes[7], single[single["panel"] == "bm25"], METHODS)
    axes[7].set_title("BM25 da solo (blu: QualT5, arancio: QDS-BM25)", fontsize=9)
    axes[7].set_xlabel("BM25 potato (%)")
    draw(axes[8], single[single["panel"] == "tasb"], METHODS)
    axes[8].set_title("TAS-B da solo", fontsize=10)
    axes[8].set_xlabel("TAS-B potato (%)")
    for i in (0, 5):
        axes[i].set_ylabel(ylabel)
    axes[9].axis("off")
    full_label = f"indice completo (WRRF: α = {full_a:.1f})" if wrrf else "indice completo"
    handles = [Line2D([], [], color=c, lw=1.8, label=f"pruning con {n}") for n, c in METHODS.values()]
    handles += [Line2D([], [], color=FULL_COLOR, ls="--", lw=1, label=full_label),
                Line2D([], [], ls="", marker="o", color="#555555", label="equivalente al completo (TOST, −5%)"),
                Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="#555555",
                       label="non equivalente")]
    axes[9].legend(handles=handles, loc="center", frameon=False, fontsize=9,
                   title="Fusione: BM25 sempre potato con QDS-BM25;\nTAS-B potato con QualT5 o QDS.\n"
                         "BM25 da solo: BM25 potato con\nQualT5 o QDS-BM25.", title_fontsize=9)
    title = f"{DATASETS[ds]} test ({n_test} query) — {ylabel} — "
    if wrrf:
        for k, meth in enumerate(METHODS):
            alpha_table(fig.add_subplot(gs[2, 5 * k:5 * k + 5]), a_sub, meth)
        fig.text(0.5, 0.025, f"celle: α tarato sul dev di {DATASETS[ds]} ({n_dev} query); α = peso di BM25",
                 ha="center", fontsize=9, color="#555555")
        fig.suptitle(title + "WRRF (α tarato sul dev), BM25 potato con QDS-BM25", fontsize=12, y=0.995)
    else:
        fig.suptitle(title + "RRF (α = 0.5), BM25 potato con QDS-BM25", fontsize=12)
        fig.tight_layout()
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    slug = f"{fusion}_{ds}_{mslug}"
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "plots" / f"{slug}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("salvato:", OUT / "plots" / f"{slug}.png", flush=True)


def main():
    if CSV.exists() and ALPHA_CSV.exists() and "--recompute" not in sys.argv:
        print(f"Uso i risultati gia' calcolati in {OUT}")
        df, al = pd.read_csv(CSV), pd.read_csv(ALPHA_CSV)
    else:
        for ds in DATASETS:
            check_masks(ds)
            build_indexes_and_runs(ds)
        df, al = compute()
    for fusion in ("rrf", "wrrf"):
        for ds in DATASETS:
            for measure in MLABEL:
                figure(df, al, fusion, ds, measure)


if __name__ == "__main__":
    main()