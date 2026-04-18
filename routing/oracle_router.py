import sys
import os
import pyterrier as pt
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.bm25_retriever import BM25Retriever

class OracleRouter:
    def __init__(self):
        self.semantic_retriever = BiEncoderRetriever().retriever()
        self.bm25_retriever = BM25Retriever().retriever()
    
    def route(self, query, qrels_df):
        res_df = pt.Experiment([self.semantic_retriever, self.bm25_retriever], query, qrels_df, eval_metrics=["ndcg_cut_10"], names=["semantic", "bm25"])
        return res_df.set_index("name")["nDCG@10"].idxmax()


        

        