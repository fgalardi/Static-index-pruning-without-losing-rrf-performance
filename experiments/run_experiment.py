import torch
import pyterrier as pt
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.bm25_retriever import BM25Retriever
from data.dataset_loader import DatasetLoader
from itertools import islice


def main():
    if not pt.java.started():
        pt.java.init()
    dataset = DatasetLoader()

    small_corpus = islice(dataset.corpus_iter(), 10)
    semantic = BiEncoderRetriever()
    bm25 = BM25Retriever()
    semantic.build_index(small_corpus)
    bm25.build_index(small_corpus)


if __name__ == "__main__":
    main()