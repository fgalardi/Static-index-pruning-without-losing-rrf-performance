"""Pruning su BEIR (NFCorpus, FiQA): RRF e WRRF fra BM25 potato con QualT5-base (zero-shot) e
TAS-B potato con QualT5-base (zero-shot) o con QDS-dense (appreso con TAS-B, Campese et al.).
Stesso schema di final_pruning.py / final_pruning_wrrf.py.

Metriche sulle query di TEST native: nDCG@10 e Recall@100 (rel >= 1).
TOST (-5%) di ogni configurazione contro il proprio completo, query per query.
  RRF : alpha = 0.5.
  WRRF: un alpha per configurazione e per metrica, tarato sul DEV nativo (griglia 0.1..0.9;
        a parita' il piu' vicino a 0.5); anche la WRRF completa e' tarata cosi'.
Figure (8): {rrf, wrrf} x {nfcorpus, fiqa} x {nDCG@10, Recall@100}; ognuna con 7 grafici di
fusione (BM25 fisso al L%, asse x = TAS-B potato), BM25 da solo (solo QualT5), TAS-B da solo
(QualT5 e QDS). Le figure WRRF hanno sotto le tabelle 7x7 degli alpha.

Fase 0: indici (PISA completo + PISA potati fisicamente con QualT5, FlexIndex TAS-B completo;
        il pruning denso e' una maschera) e run su dev e test. Cio' che esiste e' riusato.
Fase 1: test e alpha -> results/beir_pruning/all_tests.csv e alphas.csv (riusati se esistono;
        --recompute per rifarli).
Fase 2: figure in results/beir_pruning/plots/.
Lanciare dalla radice del repo:  python -u evaluation/beir_pruning.py"""
import sys
import json
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import ir_measures
from pyterrier.measures import nDCG, R
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from beir.datasets.data_loader import GenericDataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from grid_evaluation_tost import fuse, p_equiv, LEVELS, DEPTH
from retrieval.bm25_PISAretriever import BM25Retriever
from retrieval.biencoder_retriever import BiEncoderRetriever
from pruning.qds_pruning import documents_to_keep as qds_keep

# ---------------------------------------------------------------- configurazione
QDS_ROOT = Path("/home/galardi/qds-index-pruning")
MODEL_TAG = "sentence-transformers_msmarco-distilbert-base-tas-b"
DATASETS = {"nfcorpus": "NFCorpus", "fiqa": "FiQA"}

OUT = Path("results/beir_pruning")                     # separato da results/grid e final_pruning*
IDX = Path("indexes_beir_pruning")                     # separato da index_pisa*, my_index.flex, indexes/
CSV, ALPHA_CSV = OUT / "all_tests.csv", OUT / "alphas.csv"

ALPHAS = [round(a, 1) for a in np.arange(0.1, 0.91, 0.1)]
MEASURES = [nDCG@10, R@100]                            # R@100: rel >= 1 (default)
MLABEL = {"nDCG@10": ("nDCG@10", "ndcg10"), "R@100": ("Recall@100 (rel ≥ 1)", "recall100")}
METHODS = {"qt5": ("QualT5", "#2a78d6"), "qds": ("QDS", "#eb6834")}
FULL_COLOR = "#8a8a8a"


def qds_dir(ds):
    return QDS_ROOT / f"indices_{ds}_{MODEL_TAG}"


def qt5_file(ds):
    return QDS_ROOT / "qualt5_scores" / f"qualt5_scores_{ds}_pyterrier-quality_qt5-base.npy"


# ---------------------------------------------------------------- dati
_DATA = {}


def load(ds, split):
    """corpus (docno, text = title + ' ' + text, come Campese), topics, qrels del dataset/split"""
    if (ds, split) not in _DATA:
        corpus, queries, qrels = GenericDataLoader(data_folder=str(QDS_ROOT / "datasets" / ds)).load(split=split)
        corpus_df = pd.DataFrame([{"docno": str(k), "text": (v.get("title", "") + " " + v.get("text", "")).strip()}
                                  for k, v in corpus.items()])
        topics = pd.DataFrame([{"qid": str(k), "query": v} for k, v in queries.items()])
        qrels_df = pd.DataFrame([{"qid": str(q), "docno": str(d), "label": int(r)}
                                 for q, docs in qrels.items() for d, r in docs.items()])
        _DATA[(ds, split)] = (corpus_df, topics, qrels_df)
    return _DATA[(ds, split)]


# ---------------------------------------------------------------- maschere
def qt5_keep(ds, pruning_level):
    """QualT5-base zero-shot: tiene i migliori int(N * (1 - p)) documenti (stesso conteggio di QDS).
    Punteggi non definiti (NaN; 1 documento in FiQA, testo non inglese) = peggiori, potati per primi."""
    scores = np.nan_to_num(np.load(qt5_file(ds)), nan=-np.inf)
    ids = json.loads((qds_dir(ds) / "corpus_ids.json").read_text())
    assert len(scores) == len(ids), f"{ds}: punteggi QualT5 e corpus_ids di lunghezza diversa"
    n_keep = int(len(scores) * (1 - pruning_level) + 1e-9)
    return [str(ids[i]) for i in np.argsort(-scores, kind="stable")[:n_keep]]


_KEEP = {}


def keep(ds, meth, p):
    if (ds, meth, p) not in _KEEP:
        k = qt5_keep(ds, p / 100) if meth == "qt5" else [str(x) for x in qds_keep(p / 100, indices_dir=qds_dir(ds))]
        _KEEP[(ds, meth, p)] = k
    return _KEEP[(ds, meth, p)]


def check_masks(ds):
    corpus_df = load(ds, "test")[0]
    ids = json.loads((qds_dir(ds) / "corpus_ids.json").read_text())
    assert set(map(str, ids)) == set(corpus_df["docno"]), f"{ds}: corpus_ids.json diverso dal corpus BEIR"
    prev = None
    for p in LEVELS:
        a, b = keep(ds, "qt5", p), keep(ds, "qds", p)
        assert len(a) == len(b) == len(set(a)) == len(set(b)), f"{ds} {p}%: maschere di dimensione diversa"
        if prev is not None:
            assert set(a) <= prev, f"{ds} {p}%: maschere QualT5 non annidate"
        prev = set(a)
    print(f"{ds}: maschere ok ({len(ids)} doc; al 70% tenuti {len(keep(ds, 'qt5', 70))})", flush=True)


# ---------------------------------------------------------------- fase 0: indici e run
def pisa_path(ds, p=None):
    return IDX / ds / ("pisa_full" if p is None else f"pisa_qt5_{p}")


def flex_path(ds):
    return IDX / ds / "tasb.flex"


def exists(path):
    return path.exists() and any(path.iterdir())


def build_indexes(ds):
    corpus_df = load(ds, "test")[0]
    (IDX / ds).mkdir(parents=True, exist_ok=True)
    if not exists(pisa_path(ds)):
        BM25Retriever(pisa_path(ds)).build_index(corpus_df)
        print(f"{ds}: indice PISA completo creato", flush=True)
    for p in LEVELS:
        if not exists(pisa_path(ds, p)):
            BM25Retriever(pisa_path(ds, p)).build_index(corpus_df, kept_docnos=keep(ds, "qt5", p))
            print(f"{ds}: indice PISA QualT5 {p}% creato", flush=True)
    if not exists(flex_path(ds)):
        BiEncoderRetriever(str(flex_path(ds))).build_index(corpus_df)
        print(f"{ds}: FlexIndex TAS-B creato", flush=True)


def system_names():
    return (["bm25_full", "dense_full"] + [f"bm25_qt5_{p}" for p in LEVELS]
            + [f"dense_qt5_{p}" for p in LEVELS] + [f"dense_qds_{p}" for p in LEVELS])


def build(ds, name):
    if name == "bm25_full":
        return BM25Retriever(pisa_path(ds)).retriever(DEPTH)
    if name == "dense_full":
        return BiEncoderRetriever(str(flex_path(ds))).retriever(DEPTH)
    kind, p = name.rsplit("_", 1)
    p = int(p)
    if kind == "bm25_qt5":
        return BM25Retriever(pisa_path(ds, p)).retriever(DEPTH)
    if kind in ("dense_qt5", "dense_qds"):
        return BiEncoderRetriever(str(flex_path(ds)), kept_docnos=keep(ds, kind.split("_")[1], p)).retriever(DEPTH)
    raise ValueError(name)


def runs_dir(ds):
    return OUT / ds / "runs"


def make_runs(ds):
    runs_dir(ds).mkdir(parents=True, exist_ok=True)
    for name in system_names():
        missing = [s for s in ("dev", "test") if not (runs_dir(ds) / f"{s}__{name}.pkl").exists()]
        if not missing:
            continue
        retr = build(ds, name)
        for split in missing:
            run = retr(load(ds, split)[1])[["qid", "docno", "score"]]
            tmp = runs_dir(ds) / f"{split}__{name}.pkl.tmp"
            run.to_pickle(tmp)
            tmp.rename(runs_dir(ds) / f"{split}__{name}.pkl")
            print(f"{ds}: run salvata {split}__{name}", flush=True)
        del retr
        gc.collect()


class Runs:
    def __init__(self, ds, split):
        self.ds, self.split, self.cache = ds, split, {}

    def __call__(self, name):
        if name not in self.cache:
            r = pd.read_pickle(runs_dir(self.ds) / f"{self.split}__{name}.pkl")[["qid", "docno", "score"]]
            self.cache[name] = r.astype({"qid": str, "docno": str})
        return self.cache[name]


# ---------------------------------------------------------------- fase 1: test e alpha
def perquery(run, qrels):
    r = run.rename(columns={"qid": "query_id", "docno": "doc_id"})[["query_id", "doc_id", "score"]]
    q = qrels.rename(columns={"qid": "query_id", "docno": "doc_id", "label": "relevance"})
    rows = [(x.query_id, str(x.measure), x.value) for x in ir_measures.iter_calc(MEASURES, q, r)]
    df = pd.DataFrame(rows, columns=["qid", "measure", "value"]).pivot(index="qid", columns="measure", values="value")
    return df.reindex(sorted(qrels["qid"].unique()), columns=[str(m) for m in MEASURES]).fillna(0.0)


def configs():
    """(nome, metodo, L, D, run BM25, run TAS-B); il completo ha metodo/L/D = None"""
    out = [("full", None, None, None, "bm25_full", "dense_full")]
    for meth in METHODS:
        for l in LEVELS:
            for d in LEVELS:
                out.append((f"{meth}_L{l}_D{d}", meth, l, d, f"bm25_qt5_{l}", f"dense_{meth}_{d}"))
    return out


def best_alpha(scores):
    """alpha con valore massimo; a parita', il piu' vicino a 0.5 (poi il piu' piccolo)"""
    top = max(scores.values())
    tied = [a for a, s in scores.items() if np.isclose(s, top)]
    return min(tied, key=lambda a: (abs(a - 0.5), a))


def compute_ds(ds, rows, alpha_rows):
    q_dev, q_test = load(ds, "dev")[2], load(ds, "test")[2]
    n_dev, n_test = q_dev["qid"].nunique(), q_test["qid"].nunique()
    rd, rt = Runs(ds, "dev"), Runs(ds, "test")
    measures = [str(m) for m in MEASURES]

    def add(fusion, ref, pq, **keys):
        for m in measures:
            rows.append({"ds": ds, "fusion": fusion, "measure": m, **keys, "mean": pq[m].mean(),
                         "mean_full": ref[m].mean(), "p_equiv": p_equiv(ref[m], pq[m]),
                         "n_test": n_test, "n_dev": n_dev})

    # sistemi singoli (uguali per le figure RRF e WRRF)
    ref_b, ref_t = perquery(rt("bm25_full"), q_test), perquery(rt("dense_full"), q_test)
    for p in LEVELS:
        add("single", ref_b, perquery(rt(f"bm25_qt5_{p}"), q_test), panel="bm25", method="qt5", x=p)
        for meth in METHODS:
            add("single", ref_t, perquery(rt(f"dense_{meth}_{p}"), q_test), panel="tasb", method=meth, x=p)
    ref_r = perquery(fuse(rt("bm25_full"), rt("dense_full"), 0.5), q_test)
    print(f"{ds} test, completi: " + " | ".join(
        f"{n} " + " ".join(f"{m}={r[m].mean():.4f}" for m in measures)
        for n, r in (("BM25", ref_b), ("TAS-B", ref_t), ("RRF", ref_r))), flush=True)

    # RRF (alpha = 0.5)
    for _, meth, l, d, bm, de in configs()[1:]:
        add("rrf", ref_r, perquery(fuse(rt(bm), rt(de), 0.5), q_test), panel=f"fus_L{l}", method=meth, x=d)
    print(f"{ds}: RRF fatta", flush=True)

    # WRRF: alpha tarato sul dev per configurazione e metrica, valutato sul test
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
def draw(ax, sub, methods):
    ax.axhline(sub["mean_full"].iloc[0], color=FULL_COLOR, ls="--", lw=1, zorder=1)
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


def alpha_table(ax, a_sub, meth):
    ax.axis("off")
    a = a_sub[a_sub["method"] == meth]
    cells = [[f"{a[(a['L'] == l) & (a['D'] == d)]['alpha'].iloc[0]:.1f}" for d in LEVELS] for l in LEVELS]
    t = ax.table(cellText=cells, rowLabels=[f"L{l}" for l in LEVELS], colLabels=[f"D{d}" for d in LEVELS],
                 loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.scale(1, 1.25)
    ax.set_title(f"α per configurazione — TAS-B potato con {METHODS[meth][0]}", fontsize=10,
                 color=METHODS[meth][1])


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
    for ax in fus_axes:                                  # asse y condiviso solo fra i grafici di fusione
        ax.set_ylim(lo, hi)
    draw(axes[7], single[single["panel"] == "bm25"], ["qt5"])
    axes[7].set_title("BM25 da solo", fontsize=10)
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
                   title="BM25 sempre potato con QualT5;\nTAS-B potato con:", title_fontsize=9)
    title = f"{DATASETS[ds]} test ({n_test} query) — {ylabel} — "
    if wrrf:
        for k, meth in enumerate(METHODS):
            alpha_table(fig.add_subplot(gs[2, 5 * k:5 * k + 5]), a_sub, meth)
        fig.text(0.5, 0.025, f"celle: α tarato sul dev di {DATASETS[ds]} ({n_dev} query); α = peso di BM25",
                 ha="center", fontsize=9, color="#555555")
        fig.suptitle(title + "WRRF (α tarato sul dev) e sistemi singoli", fontsize=12, y=0.995)
    else:
        fig.suptitle(title + "RRF (α = 0.5) e sistemi singoli", fontsize=12)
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
            build_indexes(ds)
            make_runs(ds)
        df, al = compute()
    for fusion in ("rrf", "wrrf"):
        for ds in DATASETS:
            for measure in MLABEL:
                figure(df, al, fusion, ds, measure)


if __name__ == "__main__":
    main()