import os, sys, json, gc
from pathlib import Path
import numpy as np
import pandas as pd
import pyterrier as pt
import ir_measures
from pyterrier.measures import nDCG, R, RR
from scipy import stats

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.bm25_PISAretriever import BM25Retriever
from retrieval.biencoder_retriever import BiEncoderRetriever
from pruning.qualt5_pruning import documents_to_keep as qt5_keep
from pruning.qds_pruning import documents_to_keep as qds_keep

QDS_DIR = "/home/galardi/qds-index-pruning/indices_msmarco_all-MiniLM-L6-v2"
LEVELS = (10, 20, 30, 40, 50, 60, 70)                 # quota TOLTA, in %
ALPHAS = [round(a, 1) for a in np.arange(0.1, 0.91, 0.1)]
DEPTH, K = 1000, 60
METRICS = [nDCG@10, R(rel=2)@1000, RR(rel=2)@10]
TEST_DS = {"dl19": "irds:msmarco-passage/trec-dl-2019/judged",
           "dl20": "irds:msmarco-passage/trec-dl-2020/judged",
           "dlhard": "irds:msmarco-passage/trec-dl-hard"}
FAMILIES = {"qt5qds": "qds", "qt5qt5": "qt5"}          # famiglia -> pruning del denso
OUT = Path("results/grid"); RUNS = OUT / "runs"


def build(name):
    """Un retriever per nome di sistema singolo."""
    if name == "bm25_full":
        return BM25Retriever("index_pisa").retriever(DEPTH)
    if name == "dense_full":
        return BiEncoderRetriever("my_index.flex").retriever(DEPTH)
    kind, p = name.rsplit("_", 1)
    p = int(p)
    if kind == "bm25_qt5":
        return BM25Retriever(f"index_pisa_qt5_{p}").retriever(DEPTH)
    if kind == "dense_qt5":
        return BiEncoderRetriever("my_index.flex", kept_docnos=qt5_keep(p / 100)).retriever(DEPTH)
    if kind == "dense_qds":
        return BiEncoderRetriever("my_index.flex",
                                  kept_docnos=qds_keep(p / 100, indices_dir=QDS_DIR)).retriever(DEPTH)
    raise ValueError(name)


def system_names():
    return (["bm25_full", "dense_full"] + [f"bm25_qt5_{p}" for p in LEVELS]
            + [f"dense_qt5_{p}" for p in LEVELS] + [f"dense_qds_{p}" for p in LEVELS])


def run_all(topics):
    """Retrieval una volta per sistema e collezione, salvato su disco (riprende se interrotto)."""
    RUNS.mkdir(parents=True, exist_ok=True)
    for name in system_names():
        missing = [ds for ds in topics if not (RUNS / f"{ds}__{name}.pkl").exists()]
        if not missing:
            continue
        retr = build(name)
        for ds in missing:
            res = retr(topics[ds])[["qid", "docno", "score"]]
            res.to_pickle(RUNS / f"{ds}__{name}.pkl")
            print("run salvata:", ds, name)
        del retr; gc.collect()
    return {ds: {n: pd.read_pickle(RUNS / f"{ds}__{n}.pkl") for n in system_names()} for ds in topics}


def fuse(a, b, alpha):
    """alpha/(k+rank_a) + (1-alpha)/(k+rank_b); alpha=0.5 = RRF classico (stesso ordinamento)."""
    a = pt.model.add_ranks(a[["qid", "docno", "score"]].copy())
    b = pt.model.add_ranks(b[["qid", "docno", "score"]].copy())
    a = a.assign(sa=alpha / (K + a["rank"]))[["qid", "docno", "sa"]]
    b = b.assign(sb=(1 - alpha) / (K + b["rank"]))[["qid", "docno", "sb"]]
    m = a.merge(b, on=["qid", "docno"], how="outer")
    m["score"] = m["sa"].fillna(0.0) + m["sb"].fillna(0.0)
    m = pt.model.add_ranks(m[["qid", "docno", "score"]])
    return m[m["rank"] < DEPTH]


def to_irm(run, qrels):
    r = run.rename(columns={"qid": "query_id", "docno": "doc_id"})[["query_id", "doc_id", "score"]]
    q = qrels.rename(columns={"qid": "query_id", "docno": "doc_id", "label": "relevance"})
    return r, q


def perquery(run, qrels):
    r, q = to_irm(run, qrels)
    rows = [(x.query_id, str(x.measure), x.value) for x in ir_measures.iter_calc(METRICS, q, r)]
    df = pd.DataFrame(rows, columns=["qid", "measure", "value"])
    df = df.pivot(index="qid", columns="measure", values="value")
    return df.reindex(sorted(qrels["qid"].unique())).fillna(0.0)


def tune(a, b, qrels):
    r_q = {}
    for alpha in ALPHAS:
        r, q = to_irm(fuse(a, b, alpha), qrels)
        r_q[alpha] = ir_measures.calc_aggregate([nDCG@10], q, r)[nDCG@10]
    return max(r_q, key=r_q.get)                       # a parita' tiene il primo


def p_diff(full, pruned):
    """Stessa regola di analysis.py: Shapiro sulle differenze, poi t-test o Wilcoxon."""
    diff = pruned - full
    if (diff == 0).all():
        return 1.0
    if stats.shapiro(diff).pvalue >= 0.05:
        return stats.ttest_rel(full, pruned).pvalue
    return stats.wilcoxon(full, pruned).pvalue


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    topics, qrels = {}, {}
    for ds, irds in TEST_DS.items():
        d = pt.get_dataset(irds)
        topics[ds], qrels[ds] = d.get_topics(), d.get_qrels()
    dev = pt.get_dataset("irds:msmarco-passage/dev/small")
    topics["dev"] = dev.get_topics().sample(2000, random_state=42)
    qrels["dev"] = dev.get_qrels()

    runs = run_all(topics)

    # alfa: uno per configurazione, tunato sulle 2000 query di dev (salvato su disco)
    alpha_file = OUT / "alphas.json"
    alphas = json.loads(alpha_file.read_text()) if alpha_file.exists() else {}
    def alpha_for(key, bm, de):
        if key not in alphas:
            alphas[key] = tune(runs["dev"][bm], runs["dev"][de], qrels["dev"])
            alpha_file.write_text(json.dumps(alphas, indent=1))
        return alphas[key]

    alpha_full = alpha_for("full", "bm25_full", "dense_full")
    configs = {fam: [(f"L{l}_D{d}", f"bm25_qt5_{l}", f"dense_{dk}_{d}") for l in LEVELS for d in LEVELS]
               for fam, dk in FAMILIES.items()}

    long_rows = []
    for ds in TEST_DS:
        R_ = runs[ds]
        for fusion in ("rrf", "wrrf"):
            a_full = 0.5 if fusion == "rrf" else alpha_full
            ref = perquery(fuse(R_["bm25_full"], R_["dense_full"], a_full), qrels[ds])
            for fam in FAMILIES:
                table = {"full": {**{m: f"{ref[m].mean():.4f}" for m in ref.columns},
                                  **({"alpha": a_full} if fusion == "wrrf" else {})}}
                for label, bm, de in configs[fam]:
                    a = 0.5 if fusion == "rrf" else alpha_for(f"{fam}|{label}", bm, de)
                    pq = perquery(fuse(R_[bm], R_[de], a), qrels[ds])
                    row = {}
                    for m in ref.columns:
                        p = p_diff(ref[m], pq[m])
                        row[m] = f"{pq[m].mean():.4f}" + ("*" if p < 0.05 else "")
                        long_rows.append({"dataset": ds, "fusion": fusion, "family": fam, "config": label,
                                          "measure": m, "mean": pq[m].mean(), "mean_full": ref[m].mean(),
                                          "p_diff": p, "alpha": a})
                    if fusion == "wrrf":
                        row["alpha"] = a
                    table[label] = row
                df = pd.DataFrame.from_dict(table, orient="index")
                df.to_csv(OUT / f"{ds}_{fusion}_{fam}.csv")
                print(f"\n=== {ds} | {fusion} | {fam} ===")
                print(df.to_string())
    pd.DataFrame(long_rows).to_csv(OUT / "all_tests.csv", index=False)


if __name__ == "__main__":
    main()