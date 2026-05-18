import torch
import pyterrier as pt
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

#from data.feature_extractor import feature_extractor
from data.dataset_loader import load_beir_dataset, load_msmarco_corpus, load_msmarco_queries, load_msmarco_qrels


def main():
    queries_train = pt.get_dataset("irds:msmarco-passage/train")
    topics = queries_train.get_topics()
    qrels = queries_train.get_qrels()
    print(topics.columns)
    print(qrels.columns)
    print(topics.dtypes)
    print(qrels.dtypes)

if __name__ == "__main__":
    main()