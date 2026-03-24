import sys
import os
from retrieval.biencoder_retriever import BiEncoderRetriever  
from retrieval.bm25_retriever import BM25Retriever
from dataset_loader import DatasetLoader
import pandas as pd
import ir_measures
import pyterrier as pt


def biencoder_results_to_run(qid, results):
    run = []
    for rank, res in enumerate(results, start=1):
        run.append({
            "query_id": str(qid),
            "doc_id": str(res["docno"]),
            "score": float(res["score"]),
            "rank": rank
        })
    return run


def qrels_for_query(qid, qrels_df):
    return qrels_df[qrels_df["qid"] == qid].rename(columns={
        "qid": "query_id",
        "docno": "doc_id"
    })[["query_id", "doc_id", "relevance"]].to_dict("records")

class LabelGenerator:
    def __init__(self, dataset_df, queries_df, qrels_df):
        self.dataset_df = dataset_df
        self.queries_df = queries_df
        self.qrels = qrels_df
        self.bm25_retriever = BM25Retriever(dataset_df)
        self.biencoder_retriever = BiEncoderRetriever(dataset_df)

    def generate_labels(self):
        if not pt.started():
            pt.init()
        
        labels = []
        for _, row in self.queries_df.iterrows():
            qid = row["qid"]
            query = row["query"]
            
            biencoder_results = self.biencoder_retriever.retrieve(query)
            run = biencoder_results_to_run(qid, biencoder_results)
            qrels = qrels_for_query(qid, self.qrels)
            score = ir_measures.calc_aggregate([ir_measures.nDCG@10], qrels, run)
            results =pt.Experiment(self.bm25_retriever,self.qrels, query,eval_metrics=["ndcg_cut_10"],perquery=True)
            value = results["ndcg_cut_10"].iloc[0]
            label = "SEMANTIC" if score > value + 0.05 else "BM25"
            labels.append({
                "qid": qid,
                "label": label
            })
    
        labels_df = pd.DataFrame(labels)
        self.queries_df = self.queries_df.merge(labels_df, on="qid", how="left")
        return self.queries_df