import torch
import pyterrier as pt
import sys
import os
from pathlib import Path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

#from data.feature_extractor import feature_extractor
from data.dataset_loader import load_beir_dataset, load_msmarco_corpus, load_msmarco_queries, load_msmarco_qrels


def main():
    path = Path("/home/galardi/collections/MSMARCO/passage/collection.tsv")
    corpus = load_msmarco_corpus(path)
    path = Path("/home/galardi/collections/MSMARCO/passage/queries.train.tsv")
    queries = load_msmarco_queries(path)
    path = Path("/home/galardi/collections/MSMARCO/passage/qrels.train.tsv")
    qrels = load_msmarco_qrels(path)
if __name__ == "__main__":
    main()