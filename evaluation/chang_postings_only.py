"""BM25 potato con QualT5: indice fisico (statistiche ricalcolate) vs solo posting list
(statistiche del completo, ottenuto filtrando la run dell'indice completo).
Stesso setup di chang_tost.py: nDCG@10 su DL19+DL20 (97 query), RR@10 su dev small (6980 query)."""
import sys
from pathlib import Path
import pandas as pd
import pyterrier as pt
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chang_tost import EVALS, IRDS, perquery, p_equiv, LEVELS, RUNS
from pruning.qualt5_pruning import documents_to_keep as qt5_keep

OUT = Path("results/chang_tost")
MIN_DOCS = 10                                  # nDCG@10 e RR@10: bastano 10 documenti tenuti
VARIANTS = {"physical": ("Pruned index", "#2a78d6"),
            "postings": ("Pruned index (posting lists only)", "#eb6834")}


def load_run(ds, name):
    path = RUNS / f"{ds}__{name}.pkl"
    if not path.exists():
        sys.exit(f"Run mancante: {path}. Lancia prima chang_tost.py.")
    return pd.read_pickle(path)[["qid", "docno", "score"]]


def postings_only(run_full, kept, ds, p):
    """Ranking dell'indice completo senza i documenti potati: punteggi (e quindi IDF,
    lunghezza media, N) restano quelli del completo."""
    run = run_full[run_full["docno"].isin(kept)]
    counts = run.groupby("qid").size().reindex(run_full["qid"].unique(), fill_value=0)
    short = counts[counts < MIN_DOCS]
    if len(short):
        print(f"  ATTENZIONE {ds} {p}%: {len(short)} query con meno di {MIN_DOCS} documenti dopo il filtro")
    return run


def pooled(series_by_ds):
    return pd.concat([s.rename(index=lambda q, ds=ds: f"{ds}_{q}") for ds, s in series_by_ds.items()])


def compute():
    qrels = {ds: pt.get_dataset(irds).get_qrels() for ds, irds in IRDS.items()}
    full_runs = {ds: load_run(ds, "bm25_full") for ds in IRDS}
    rows = []
    ref = {ev: pooled({ds: perquery(full_runs[ds], qrels[ds], m) for ds in dss})
           for ev, (_, dss, m) in EVALS.items()}
    for p in LEVELS:
        kept = set(map(str, qt5_keep(p / 100)))
        print(f"livello {p}%: {len(kept)} documenti tenuti")
        for ev, (_, dss, measure) in EVALS.items():
            per_variant = {
                "physical": {ds: perquery(load_run(ds, f"bm25_qt5_{p}"), qrels[ds], measure) for ds in dss},
                "postings": {ds: perquery(postings_only(full_runs[ds], kept, ds, p), qrels[ds], measure)
                             for ds in dss},
            }
            for variant, by_ds in per_variant.items():
                pq = pooled(by_ds).reindex(ref[ev].index).fillna(0.0)
                rows.append({"eval": ev, "measure": str(measure), "variant": variant, "pruned": p,
                             "mean": pq.mean(), "mean_full": ref[ev].mean(),
                             "retention": pq.mean() / ref[ev].mean() * 100,
                             "p_equiv": p_equiv(ref[ev], pq)})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "bm25_postings_only.csv", index=False)
    return df


def print_table(df):
    t = df.assign(cell=df["mean"].map("{:.4f}".format) + df["p_equiv"].lt(0.05).map({True: "≈", False: ""}))
    t = t.pivot(index="pruned", columns=["eval", "variant"], values="cell")
    full = df.drop_duplicates(["eval", "variant"]).set_index(["eval", "variant"])["mean_full"].map("{:.4f}".format)
    t.loc["full"] = full
    t = t.loc[["full"] + list(LEVELS), [(e, v) for e in EVALS for v in VARIANTS]]
    print("\n=== BM25: indice fisico vs solo posting list ===  (≈: TOST -5%)")
    print(t.to_string())


def plot(df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, (ev, (title, _, measure)) in zip(axes, EVALS.items()):
        sub = df[df["eval"] == ev]
        full = sub["mean_full"].iloc[0]
        ax.axhline(full, color="#8a8a8a", ls="--", lw=1, zorder=1)
        for variant, (_, color) in VARIANTS.items():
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
    handles = [Line2D([], [], color=c, lw=1.8, label=l) for l, c in VARIANTS.values()]
    handles += [Line2D([], [], color="#8a8a8a", ls="--", lw=1, label="Indice completo"),
                Line2D([], [], ls="", marker="o", color="#555555", label="equivalente (TOST, −5%)"),
                Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="#555555",
                       label="non equivalente")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "plots" / f"bm25_postings_only.{ext}", dpi=200, bbox_inches="tight")
    print(f"\nGrafico salvato in {OUT / 'plots'}")


if __name__ == "__main__":
    df = compute()
    print_table(df)
    plot(df)