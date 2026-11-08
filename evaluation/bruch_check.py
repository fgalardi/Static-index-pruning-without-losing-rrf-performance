"""Confronto con Bruch et al. (TOIS 2023, App. B, Tab. 6): BM25, TAS-B e RRF classica
(alpha = 0.5, k = 60) su MS MARCO Dev small (6980 query), nDCG@1000 e Recall@1000 (rel >= 1).
Usa le run gia' esistenti (configurazione del progetto: PISA porter2 + stopword Terrier,
TAS-B FlexIndex) e la fuse di grid_evaluation_tost.py.
Stampa a schermo e salva:  results/bruch_check/metrics.csv  (medie per sistema)
                           results/bruch_check/ttests.csv   (t-test appaiati)"""
import sys
from pathlib import Path
import pandas as pd
import pyterrier as pt
import ir_measures
from pyterrier.measures import nDCG, R
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid_evaluation_tost import fuse, RUNS

METRICS = [nDCG@1000, R@1000]                 # qrels di dev binari: rilevanza >= 1
PAPER = {"BM25": 0.309, "TAS-B": 0.477, "RRF": 0.434}   # nDCG@1000, Tab. 6
OUT = Path("results/bruch_check")


def perquery(run, qrels, qids):
    r = run.rename(columns={"qid": "query_id", "docno": "doc_id"})[["query_id", "doc_id", "score"]]
    q = qrels.rename(columns={"qid": "query_id", "docno": "doc_id", "label": "relevance"})
    rows = [(x.query_id, str(x.measure), x.value) for x in ir_measures.iter_calc(METRICS, q, r)]
    df = pd.DataFrame(rows, columns=["qid", "measure", "value"]).pivot(index="qid", columns="measure", values="value")
    return df.reindex(qids).fillna(0.0)


def main():
    dev = pt.get_dataset("irds:msmarco-passage/dev/small")
    qrels = dev.get_qrels()
    qids = sorted(dev.get_topics()["qid"])
    bm25 = pd.read_pickle(RUNS / "devsmall__bm25_full.pkl")[["qid", "docno", "score"]]
    tasb = pd.read_pickle(RUNS / "devsmall__dense_full.pkl")[["qid", "docno", "score"]]
    systems = {"BM25": bm25, "TAS-B": tasb, "RRF": fuse(bm25, tasb, 0.5)}
    pq = {name: perquery(run, qrels, qids) for name, run in systems.items()}
    print(f"MS MARCO Dev small: {len(qids)} query\n")

    cols = [str(m) for m in METRICS]
    table = pd.DataFrame({name: pq[name][cols].mean() for name in systems}).T
    table["nDCG@1000 paper"] = pd.Series(PAPER)
    print(table.round(4).to_string())

    print("\nt-test appaiato a due code (come nel paper; * = p < 0.01)")
    tests = []
    for a, b in (("RRF", "TAS-B"), ("RRF", "BM25"), ("TAS-B", "BM25")):
        cells = []
        for m in cols:
            p = stats.ttest_rel(pq[a][m], pq[b][m]).pvalue
            diff = pq[a][m].mean() - pq[b][m].mean()
            cells.append(f"{m}: {diff:+.4f} (p={p:.2e}){'*' if p < 0.01 else ''}")
            tests.append({"system_a": a, "system_b": b, "measure": m,
                          "diff": diff, "p_value": p, "significant_p<0.01": p < 0.01})
        print(f"  {a} vs {b}:  " + "   ".join(cells))

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "metrics.csv", index_label="system")
    pd.DataFrame(tests).to_csv(OUT / "ttests.csv", index=False)
    print(f"\nSalvati {OUT / 'metrics.csv'} e {OUT / 'ttests.csv'}")


if __name__ == "__main__":
    main()