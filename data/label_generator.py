import pyterrier as pt
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.bm25_retriever import BM25Retriever


def generate_labels(queries_df,qrels_df, epsilon):
    semantic_retriever = BiEncoderRetriever().retriever()
    bm25_retriever = BM25Retriever().retriever()
    results_df = pt.Experiment([semantic_retriever, bm25_retriever], queries_df, qrels_df, eval_metrics=["ndcg_cut_10"], names=["semantic", "bm25"], perquery=True)
    aggregate = results_df.pivot(index="qid", columns="name", values="nDCG@10").reset_index()
    aggregate["label"] = (aggregate["semantic"] > (aggregate["bm25"]) + epsilon).map({
        True: "semantic",
        False: "bm25"
    })
    return queries_df.merge(aggregate[["qid", "label"]], on="qid", how="left")


