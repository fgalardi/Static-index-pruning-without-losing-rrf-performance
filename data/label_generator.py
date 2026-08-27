import pyterrier as pt
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.bm25_retriever import BM25Retriever
from data.dataset_loader import load_msmarco_queries, load_msmarco_qrels
from pathlib import Path


def generate_labels(queries_df, qrels_df, epsilon, bm25=None, biencoder=None):
    """:param bm25/biencoder: retriever objects for the collection being
    labelled. Default to the MS MARCO indexes."""
    semantic_retriever = (biencoder or BiEncoderRetriever()).retriever(10)
    bm25_retriever = (bm25 or BM25Retriever()).retriever(10)
    results_df = pt.Experiment([semantic_retriever, bm25_retriever], queries_df, qrels_df, eval_metrics=["ndcg_cut_10"], names=["semantic", "bm25"], perquery=True)
    aggregate = results_df.pivot(index="qid", columns="name", values="value").reset_index()
    aggregate["label"] = (aggregate["semantic"] > (aggregate["bm25"]) + epsilon).map({
        True: "semantic",
        False: "bm25"
    })
    return queries_df.merge(aggregate[["qid", "label"]], on="qid", how="left")


def main():
    path_queries = Path("/data/collections/MSMARCO/passage/queries.train.tsv")
    path_qrels = Path("/data/collections/MSMARCO/passage/qrels.train.tsv")
    queries_df = load_msmarco_queries(path_queries)
    qrels_df = load_msmarco_qrels(path_qrels)
    valid_qids = set(qrels_df["qid"].unique())
    queries_df = queries_df[queries_df["qid"].isin(valid_qids)]
    epsilon = 0.05
    labeled_queries = generate_labels(queries_df, qrels_df, epsilon)
    labeled_queries.to_parquet("./labeled_queries.parquet", index=False)



    path_queries = Path("/data/collections/MSMARCO/passage/queries.dev.tsv")
    path_qrels = Path("/data/collections/MSMARCO/passage/qrels.dev.tsv")
    queries_df = load_msmarco_queries(path_queries)
    qrels_df = load_msmarco_qrels(path_qrels)
    valid_qids = set(qrels_df["qid"].unique())
    queries_df = queries_df[queries_df["qid"].isin(valid_qids)]
    epsilon = 0.05
    labeled_queries = generate_labels(queries_df, qrels_df, epsilon)
    labeled_queries.to_parquet("./labeled_queries_dev.parquet", index=False)

if __name__ == "__main__":
    main()

