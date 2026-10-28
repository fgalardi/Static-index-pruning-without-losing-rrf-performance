"""BM25 potato con QualT5 solo a livello di posting list (statistiche, lessico e IDF
dell'indice completo), tramite BM25Retriever(kept_docnos=...) sull'indice completo.
Fase 1: crea (se mancano) le run {ds}__bm25_qt5post_{p}.pkl per dl19, dl20, devsmall, dlhard.
Fase 2: figura come i due pannelli in alto di chang_alignment, con le due curve
        "Pruned index" (indice fisico) e "Pruned index (posting lists only)".
Salva solo le run e la figura; tabelle e controlli sono stampati a schermo."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyterrier as pt
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chang_tost import EVALS, IRDS, perquery, p_equiv, LEVELS, RUNS
from retrieval.bm25_PISAretriever import BM25Retriever
from pruning.qualt5_pruning import documents_to_keep as qt5_keep

DEPTH = 1000
RUN_DS = {**IRDS, "dlhard": "irds:msmarco-passage/trec-dl-hard"}   # dlhard: solo run, non nel grafico
PLOTS = Path("results/chang_tost/plots")
VARIANTS = {"physical": ("Pruned index", "#2a78d6", "bm25_qt5"),
            "postings": ("Pruned index (posting lists only)", "#eb6834", "bm25_qt5post")}


def run_path(ds, name):
    return RUNS / f"{ds}__{name}.pkl"


def load_run(ds, name):
    path = run_path(ds, name)
    if not path.exists():
        sys.exit(f"Run mancante: {path}")
    return pd.read_pickle(path)[["qid", "docno", "score"]]


# ---------------------------------------------------------------- fase 1: run
def check_identity(topics):
    """Maschera con tutti i documenti: deve ridare la run dell'indice completo."""
    print("Controllo: maschera con tutti i documenti vs bm25_full su dl19")
    masked = BM25Retriever(kept_docnos=qt5_keep(0.0)).retriever(DEPTH)(topics)
    full = load_run("dl19", "bm25_full")
    bad = []
    for qid, g in full.groupby("qid"):
        m = masked[masked["qid"] == qid]
        a, b = np.sort(g["score"].values), np.sort(m["score"].values)   # robusto ai pareggi
        if len(a) != len(b) or not np.allclose(a, b):
            bad.append(qid)
    if bad:
        sys.exit(f"  ERRORE: {len(bad)} query diverse dal completo (es. {bad[:5]}). Mi fermo.")
    print(f"  ok: {full['qid'].nunique()} query identiche al completo\n")


def check_run(run, full, kept, ds, p):
    """Coerenza con l'indice completo: i documenti tenuti fra i primi DEPTH del completo
    devono comparire tutti nella run mascherata (stessi punteggi, quindi un sottoinsieme)."""
    expected = full[full["docno"].isin(kept)]
    found = expected.merge(run[["qid", "docno"]], on=["qid", "docno"], how="inner")
    n = run.groupby("qid").size()
    print(f"  {ds} {p}%: {len(n)} query, {(n < DEPTH).sum()} con meno di {DEPTH} documenti | "
          f"tenuti dal completo ritrovati: {len(found)}/{len(expected)}")


def make_runs():
    topics = {ds: pt.get_dataset(irds).get_topics() for ds, irds in RUN_DS.items()}
    missing = [(p, ds) for p in LEVELS for ds in RUN_DS
               if not run_path(ds, f"bm25_qt5post_{p}").exists()]
    if not missing:
        print("Run bm25_qt5post gia' presenti: salto la fase 1\n")
        return
    check_identity(topics["dl19"])
    for p in LEVELS:
        todo = [ds for (lv, ds) in missing if lv == p]
        if not todo:
            continue
        print(f"livello {p}%")
        kept = set(map(str, qt5_keep(p / 100)))
        retr = BM25Retriever(kept_docnos=kept).retriever(DEPTH)
        for ds in todo:
            run = retr(topics[ds])[["qid", "docno", "score"]]
            if run_path(ds, "bm25_full").exists():
                check_run(run, load_run(ds, "bm25_full"), kept, ds, p)
            run.to_pickle(run_path(ds, f"bm25_qt5post_{p}"))
        del retr, kept
    print()


# ---------------------------------------------------------------- fase 2: confronto
def pooled(series_by_ds):
    return pd.concat([s.rename(index=lambda q, ds=ds: f"{ds}_{q}") for ds, s in series_by_ds.items()])


def compute():
    qrels = {ds: pt.get_dataset(IRDS[ds]).get_qrels() for ds in IRDS}
    rows = []
    for ev, (_, dss, measure) in EVALS.items():
        ref = pooled({ds: perquery(load_run(ds, "bm25_full"), qrels[ds], measure) for ds in dss})
        for variant, (_, _, prefix) in VARIANTS.items():
            for p in LEVELS:
                pq = pooled({ds: perquery(load_run(ds, f"{prefix}_{p}"), qrels[ds], measure) for ds in dss})
                pq = pq.reindex(ref.index).fillna(0.0)
                rows.append({"eval": ev, "variant": variant, "pruned": p, "mean": pq.mean(),
                             "mean_full": ref.mean(), "p_equiv": p_equiv(ref, pq)})
    return pd.DataFrame(rows)


def print_table(df):
    t = df.assign(cell=df["mean"].map("{:.4f}".format) + df["p_equiv"].lt(0.05).map({True: "≈", False: ""}))
    t = t.pivot(index="pruned", columns=["eval", "variant"], values="cell")
    full = df.drop_duplicates(["eval", "variant"]).set_index(["eval", "variant"])["mean_full"].map("{:.4f}".format)
    t.loc["full"] = full
    t = t.loc[["full"] + list(LEVELS), [(e, v) for e in EVALS for v in VARIANTS]]
    print("=== BM25: indice fisico vs solo posting list ===  (dl: nDCG@10 DL19+20, dev: RR@10; ≈: TOST -5%)")
    print(t.to_string())


def plot(df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, (ev, (title, _, measure)) in zip(axes, EVALS.items()):
        sub = df[df["eval"] == ev]
        full = sub["mean_full"].iloc[0]
        ax.axhline(full, color="#8a8a8a", ls="--", lw=1, zorder=1)
        for variant, (_, color, _) in VARIANTS.items():
            g = sub[sub["variant"] == variant].sort_values("pruned")
            ax.plot([0] + g["pruned"].tolist(), [full] + g["mean"].tolist(), color=color, lw=1.8, zorder=2)
            eq = g["p_equiv"] < 0.05
            ax.scatter(g["pruned"][~eq], g["mean"][~eq], s=30, facecolor="white",
                       edgecolor=color, lw=1.4, zorder=3)
            ax.scatter(g["pruned"][eq], g["mean"][eq], s=30, color=color, zorder=4)
        ax.set_title(f"BM25 — {title}", fontsize=10)
        ax.set_ylabel(str(measure).replace("RR@10", "MRR@10"))
        ax.set_xlabel("Collezione potata (%)")
        ax.set_xticks([0] + list(LEVELS))
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color=c, lw=1.8, label=l) for l, c, _ in VARIANTS.values()]
    handles += [Line2D([], [], color="#8a8a8a", ls="--", lw=1, label="Indice completo"),
                Line2D([], [], ls="", marker="o", color="#555555", label="equivalente (TOST, −5%)"),
                Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="#555555",
                       label="non equivalente")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    PLOTS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(PLOTS / f"bm25_postings_masked.{ext}", dpi=200, bbox_inches="tight")
    print(f"\nGrafico salvato in {PLOTS / 'bm25_postings_masked.png'} (e .pdf)")


if __name__ == "__main__":
    make_runs()
    df = compute()
    print_table(df)
    plot(df)