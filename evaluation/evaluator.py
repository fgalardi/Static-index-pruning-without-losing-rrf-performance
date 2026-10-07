import os
import sys
import pandas as pd
import pyterrier as pt
import pyterrier_alpha as pta
from pyterrier.measures import nDCG, R, RR
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.bm25_PISAretriever import BM25Retriever
from retrieval.biencoder_retriever import BiEncoderRetriever
from pruning.qds_pruning import documents_to_keep as qds_keep
from pruning.qualt5_pruning import documents_to_keep as qt5_keep

DATASETS = {
    "dl19":   "irds:msmarco-passage/trec-dl-2019/judged",
    "dl20":   "irds:msmarco-passage/trec-dl-2020/judged",
    "dlhard": "irds:msmarco-passage/trec-dl-hard",
}
METRICS = [nDCG@10, R(rel=2)@1000, RR(rel=2)@10]



def weighted_rrf(res_a, res_b, alpha, k=60, num_results=1000):
    """score = alpha/(k+rank_a) + (1-alpha)/(k+rank_b). alpha=1 solo a, alpha=0 solo b."""
    a = res_a[["qid", "docno", "rank"]].assign(sa=alpha / (k + res_a["rank"]))
    b = res_b[["qid", "docno", "rank"]].assign(sb=(1 - alpha) / (k + res_b["rank"]))
    m = a.drop(columns="rank").merge(b.drop(columns="rank"), on=["qid", "docno"], how="outer")
    m["score"] = m["sa"].fillna(0.0) + m["sb"].fillna(0.0)
    m = pt.model.add_ranks(m[["qid", "docno", "score"]])
    return m[m["rank"] < num_results]


def tune_alpha(bm25, dense, n_queries=2000, seed=42):
    ds = pt.get_dataset("irds:msmarco-passage/dev/small")
    topics = ds.get_topics().sample(n_queries, random_state=seed)
    qrels = ds.get_qrels()
    res_bm25, res_dense = bm25(topics), dense(topics)      # retrieval una volta sola

    alphas = [round(a, 2) for a in np.arange(0.0, 1.01, 0.1)]
    table = pt.Experiment(
        [weighted_rrf(res_bm25, res_dense, a) for a in alphas],
        topics, qrels, [nDCG@10], names=[str(a) for a in alphas])
    print(table)
    return float(table.loc[table["nDCG@10"].idxmax(), "name"])


def evaluate(bm25, dense, tag, out_dir="results", alpha=0.5):
    """bm25, dense: retriever PyTerrier. tag: 'full', 'pruned30', ..."""
    os.makedirs(out_dir, exist_ok=True)
    for name, irds in DATASETS.items():
        ds = pt.get_dataset(irds)
        topics, qrels = ds.get_topics(), ds.get_qrels()

        res_bm25 = bm25(topics)
        res_dense = dense(topics)
        res_rrf = pta.fusion.rr_fusion(res_bm25, res_dense, k=60, num_results=1000)
        res_wrrf = weighted_rrf(res_bm25, res_dense, alpha)

        perquery = pt.Experiment(
            [res_bm25, res_dense, res_rrf, res_wrrf], topics, qrels, METRICS,
            names=[f"bm25_{tag}", f"dense_{tag}", f"rrf_{tag}", f"wrrf_{tag}"], perquery=True)
        perquery.to_csv(f"{out_dir}/{name}_{tag}_perquery.csv", index=False)
        print(name, tag)
        print(perquery.groupby(["name", "measure"])["value"].mean().unstack())





def main():
    bm25 = BM25Retriever("index_pisa").retriever(1000)
    dense = BiEncoderRetriever("my_index.flex").retriever(1000)

    bm25_pruned = BM25Retriever("index_pisa_qt5_30").retriever(1000)
    """
    dense_pruned = BiEncoderRetriever(
        "my_index.flex",
        kept_docnos=qds_keep(0.30, indices_dir="/home/galardi/qds-index-pruning/indices_msmarco_all-MiniLM-L6-v2"),
    ).retriever(1000)
    """
    dense_pruned = BiEncoderRetriever("my_index.flex", kept_docnos=qt5_keep(0.30)).retriever(1000)
    alpha = tune_alpha(bm25, dense)
    evaluate(bm25, dense, tag="full", alpha=alpha)

    alpha_pruned = tune_alpha(bm25_pruned, dense_pruned)
    evaluate(bm25_pruned, dense_pruned, tag="pruned30", alpha=alpha_pruned) 


if __name__ == "__main__":
    main()