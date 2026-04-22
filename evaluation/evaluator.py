import pyterrier as pt
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from routing.feature_router import FeatureRouter
from routing.neural_routing import NeuralRouter
from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.bm25_retriever import BM25Retriever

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