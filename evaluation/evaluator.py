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

def route_and_retrieve(inp):
    sparse_q = inp[inp["route"] == "bm25"]
    dense_q  = inp[inp["route"] == "semantic"]

    outs = []
    if not sparse_q.empty:
        outs.append(bm25_retriever.transform(sparse_q))
    if not dense_q.empty:
        outs.append(bi_encoder_retriever.transform(dense_q))

    if not outs:
        return pd.DataFrame(columns=["qid", "docno", "score", "rank"])

    return pd.concat(outs, ignore_index=True)

conditional_retriever = pt.apply.generic(route_and_retrieve)

router_model = NeuralRouter()
clf = router_model.classifier()

def add_route(df):
    texts = df["query"].tolist()
    
    preds = clf(texts, truncation=True)

    # preds è lista di dict tipo:
    # [{'label': 'bm25', 'score': 0.9}, ...]

    df = df.copy()
    df["route"] = [p["label"] for p in preds]
    
    return df

query_router = pt.apply.generic(add_route)

pipe = query_router >> conditional_retriever