"""Allineamento completo a Chang et al. (SIGIR'24): TOST -5% su
   - nDCG@10 su DL19+DL20 unite (97 query)
   - RR@10 su MS MARCO dev small (6980 query, qrels binari)
per BM25 e TAS-B potati con QualT5. 4 pannelli: righe BM25/TAS-B, colonne DL/Dev."""
import sys
from pathlib import Path
import pandas as pd
import pyterrier as pt
import ir_measures
from pyterrier.measures import nDCG, RR
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid_evaluation_tost import build, p_equiv, LEVELS, RUNS   # stesse run, stesso test

# pannello -> (titolo, dataset delle run, misura)
EVALS = {"dl": ("TREC DL19+DL20", ["dl19", "dl20"], nDCG@10),
         "dev": ("MS MARCO Dev small", ["devsmall"], RR@10)}
IRDS = {"dl19": "irds:msmarco-passage/trec-dl-2019/judged",
        "dl20": "irds:msmarco-passage/trec-dl-2020/judged",
        "devsmall": "irds:msmarco-passage/dev/small"}
SYSTEMS = {"BM25": ("bm25_full", "bm25_qt5"), "TAS-B": ("dense_full", "dense_qt5")}
OUT = Path("results/chang_tost")
COLOR = "#2a78d6"


def get_run(ds, name, topics):
    """Run salvata se c'e'; altrimenti la calcola e la salva (stesso formato di grid_eval).
    NB: 'devsmall' e' la dev small intera; 'dev' in RUNS sono solo le 2000 query di tuning."""
    path = RUNS / f"{ds}__{name}.pkl"
    if not path.exists():
        print("calcolo run:", ds, name)
        build(name)(topics[ds])[["qid", "docno", "score"]].to_pickle(path)
    return pd.read_pickle(path)


def perquery(run, qrels, measure):
    r = run.rename(columns={"qid": "query_id", "docno": "doc_id"})[["query_id", "doc_id", "score"]]
    q = qrels.rename(columns={"qid": "query_id", "docno": "doc_id", "label": "relevance"})
    s = pd.Series({x.query_id: x.value for x in ir_measures.iter_calc([measure], q, r)})
    return s.reindex(sorted(qrels["qid"].unique())).fillna(0.0)


def pooled(dss, name, topics, qrels, measure):
    # qid distinti fra DL19 e DL20: prefisso il dataset e concateno
    return pd.concat([perquery(get_run(ds, name, topics), qrels[ds], measure)
                      .rename(index=lambda q, ds=ds: f"{ds}_{q}") for ds in dss])


def compute():
    topics, qrels = {}, {}
    for ds, irds in IRDS.items():
        d = pt.get_dataset(irds)
        topics[ds], qrels[ds] = d.get_topics(), d.get_qrels()
    rows = []
    for ev, (_, dss, measure) in EVALS.items():
        for sysname, (full_name, prefix) in SYSTEMS.items():
            ref = pooled(dss, full_name, topics, qrels, measure)
            print(f"{ev} | {sysname}: {len(ref)} query")
            for p in LEVELS:
                pq = pooled(dss, f"{prefix}_{p}", topics, qrels, measure).reindex(ref.index).fillna(0.0)
                rows.append({"eval": ev, "measure": str(measure), "system": sysname, "pruned": p,
                             "mean": pq.mean(), "mean_full": ref.mean(),
                             "retention": pq.mean() / ref.mean() * 100,
                             "p_equiv": p_equiv(ref, pq)})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "all_tests.csv", index=False)
    return df


def print_table(df):
    t = df.assign(cell=df["mean"].map("{:.4f}".format) + df["p_equiv"].lt(0.05).map({True: "≈", False: ""}))
    t = t.pivot(index="pruned", columns=["system", "eval"], values="cell")
    full = df.drop_duplicates(["system", "eval"]).set_index(["system", "eval"])["mean_full"].map("{:.4f}".format)
    t.loc["full"] = full
    t = t.loc[["full"] + list(LEVELS), [(s, e) for s in SYSTEMS for e in EVALS]]
    t.to_csv(OUT / "chang_table.csv")
    print("\n=== Allineamento Chang ===  (dl: nDCG@10 su DL19+20, dev: RR@10 su dev small; ≈: TOST -5%)")
    print(t.to_string())


def plot(df):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True)
    for r, sysname in enumerate(SYSTEMS):
        for c, (ev, (title, _, measure)) in enumerate(EVALS.items()):
            ax = axes[r, c]
            g = df[(df["system"] == sysname) & (df["eval"] == ev)].sort_values("pruned")
            full = g["mean_full"].iloc[0]
            ax.axhline(full, color="#8a8a8a", ls="--", lw=1, label="Indice completo", zorder=1)
            ax.plot([0] + g["pruned"].tolist(), [full] + g["mean"].tolist(),
                    color=COLOR, lw=1.8, label="QualT5-Base", zorder=2)
            eq = g["p_equiv"] < 0.05
            ax.scatter(g["pruned"][~eq], g["mean"][~eq], s=30, facecolor="white",
                       edgecolor=COLOR, lw=1.4, zorder=3)
            ax.scatter(g["pruned"][eq], g["mean"][eq], s=30, color=COLOR, zorder=4)
            ax.set_title(f"{sysname} — {title}", fontsize=10)
            ax.set_ylabel(str(measure).replace("RR@10", "MRR@10"))
            if r == 1:
                ax.set_xlabel("Collezione potata (%)")
            ax.set_xticks([0] + list(LEVELS))
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Pallino pieno: equivalente al completo (TOST, −5%, p < 0.05)", fontsize=11)
    fig.tight_layout()
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "plots" / f"chang_alignment.{ext}", dpi=200, bbox_inches="tight")
    print(f"\nGrafico salvato in {OUT / 'plots'}")


if __name__ == "__main__":
    df = compute()
    print_table(df)
    plot(df)