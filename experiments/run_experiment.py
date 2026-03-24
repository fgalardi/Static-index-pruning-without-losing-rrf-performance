import torch
import pyterrier as pt
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.bm25_retriever import BM25Retriever
from data.dataset_loader import DatasetLoader


def main():
    if not pt.java.started():
        pt.java.init()
    dataset = DatasetLoader()
    semantic_retriever = BiEncoderRetriever().retriever()
    bm25_retriever = BM25Retriever().retriever()
    res = pt.Experiment([semantic_retriever, bm25_retriever], dataset.topics(), dataset.qrels(), eval_metrics=["ndcg_cut_10"], perquery=True)
    print(res)



if __name__ == "__main__":
    main()