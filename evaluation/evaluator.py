import pyterrier as pt
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from routing.feature_router import FeatureRouter
from routing.neural_routing import NeuralRouter
from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.bm25_retriever import BM25Retriever
import random
from scipy.stats import shapiro, ttest_rel, wilcoxon

bi_encoder_retriever = BiEncoderRetriever().retriever()
bm25_retriever = BM25Retriever().retriever()
clf = NeuralRouter().classifier()


bm25_branch = (
    pt.apply.generic(lambda df: df[df["route"] == "bm25"])
    >> bm25_retriever
)

dense_branch = (
    pt.apply.generic(lambda df: df[df["route"] == "semantic"])
    >> bi_encoder_retriever
)


query_router = pt.apply.generic(
    lambda df: df.assign(
        route=[p["label"] for p in clf(df["query"].tolist(), truncation=True)]
    )
)

pipe = query_router >> (bm25_branch + dense_branch)

class evaluator:
    def __init__(self):
        self.biencoder = BiEncoderRetriever()
        self.bm25 = BM25Retriever()
        self.neural_router = NeuralRouter()
        self.feature_router = FeatureRouter()
        self.random_retriever = pt.apply.by_query(lambda df: self.bm25.retriever()(df) if random.random() < 0.5 else self.biencoder.retriever()(df))
        self.neuralrouter_retriever = self.neural_router.transformer() >> (self.bm25.transformer() + self.biencoder.transformer())
        self.featurerouter_retriever = self.feature_router.transformer() >> (self.bm25.transformer() + self.biencoder.transformer())
        self.bm25_retriever = self.bm25.retriever()
        self.biencoder_retriever = self.biencoder.retriever()
        self.lin_comb_retriever = (self.bm25_retriever + self.biencoder_retriever)
        
    def evaluate_rankings(self,queries_df,qrels_df):
        results = pt.Experiment([self.random_retriever, self.neuralrouter_retriever, self.featurerouter_retriever, self.bm25_retriever, self.biencoder_retriever, self.lin_comb_retriever], queries_df, qrels_df, eval_metrics=["ndcg_cut_10", "recip_rank_cut_10", "map_cut_100"], names=["random", "neural_router", "feature_router", "bm25", "biencoder", "lin_comb"],perquery=True)
        return results.pivot(index="qid", columns="name", values=["ndcg_cut_10","recip_rank_cut_10","map_cut_100"])
    
    def statistical_test(self, pivot, metric, retriever1, retriever2,alpha=0.05):
        diff = pivot[metric][retriever1] - pivot[metric][retriever2]
        
        stat, p = shapiro(diff)

        if p > alpha:
            return ttest_rel(pivot[metric][retriever1], pivot[metric][retriever2])
        else:
            return wilcoxon(pivot[metric][retriever1], pivot[metric][retriever2])
    
    

    