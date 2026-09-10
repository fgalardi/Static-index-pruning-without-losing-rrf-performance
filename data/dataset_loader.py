import os
import sys
from collections import namedtuple

import pyterrier as pt
from beir import util
from beir.datasets.data_loader import GenericDataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.beir_collections import load_beir_as_frames

#da fare quando voglio usare i dataset di ir_datasets già scaricati
#from dotenv import load_dotenv
#load_dotenv()



def load_beir_dataset(dataset_name):

    corpus, queries, qrels = GenericDataLoader(
        f"../data/beir_datasets/{dataset_name}"
    ).load(split="test")
    return corpus, queries, qrels


from pathlib import Path
import pandas as pd


def load_msmarco_corpus(path):

    return pd.read_csv(
        path,
        sep="\t",
        names=["docno", "text"],
        dtype=str,
        compression="infer",
    )


def load_msmarco_queries(path):

    return pd.read_csv(
        path,
        sep="\t",
        names=["qid", "query"],
        dtype=str,
        compression="infer",
    )


def load_msmarco_qrels(path, sep="\t"):
    """
    :param sep: "\\t" for the MS MARCO .tsv qrels. TREC-format qrels files
        (e.g. the TREC DL 2019 2019qrels-pass.txt) are SPACE separated, so
        pass sep=r"\\s+" for those.
    """
    return pd.read_csv(
        path,
        sep=sep,
        names=["qid", "iteration", "docno", "label"],
        dtype={
            "qid": str,
            "iteration": str,
            "docno": str,
            "label": int,
        },
        compression="infer",
    )


# --------------------------------------------------------------- NFCorpus
#
# NFCorpus as a second collection for the whole pipeline (not just for the
# zero-shot experiment), so it needs the train/dev/test splits, not only
# test.
#
# The download and the dataframe conversion are the ones already used by
# the zero-shot experiment (data/beir_collections.py): same zip, same
# directory under data/beir_datasets/, same column names. Nothing here
# fetches the collection a second time.

NFCORPUS_SPLITS = ("train", "dev", "test")

# A named pair rather than a bare tuple, so call sites read
# `splits["dev"].topics` instead of `per_split["dev"][0]`. It IS a tuple,
# so `topics, qrels = splits["dev"]` keeps working.
Split = namedtuple("Split", ["topics", "qrels"])


def load_nfcorpus(splits=NFCORPUS_SPLITS):
    """
    NFCorpus (BEIR release) as the dataframes the rest of the project uses.

    Downloads the BEIR zip into data/beir_datasets/nfcorpus on the first
    call and reuses it afterwards.

    Title and body are concatenated into a single `text` field. That is
    BEIR convention, and it is also what our indexers assume: both
    BM25Retriever and BiEncoderRetriever index one field. In NFCorpus the
    title is the article title and the body its abstract, so indexing them
    separately -- or dropping the title -- would throw away the most
    discriminative terms in the collection.

    The corpus is shared by the three splits (3.6k documents, so ONE BM25
    index and ONE dense index for the whole experiment); only topics and
    qrels are split-dependent.

    Usage:

        corpus_df, splits = load_nfcorpus()
        splits["train"].topics    # qid, query
        splits["train"].qrels     # qid, docno, label
        splits["dev"].topics, splits["test"].qrels, ...

    :return: (corpus_df[docno,text], {split: Split(topics_df, qrels_df)})
    """
    corpus_df = None
    per_split = {}
    for split in splits:
        # A fresh loader per split, via load_beir_as_frames: BEIR's
        # GenericDataLoader filters its cached `queries` down to the qrels
        # of the split it just loaded, so reusing one instance across
        # splits would silently lose the other splits' queries. Re-reading
        # 3.6k documents three times costs nothing.
        corpus, topics, qrels = load_beir_as_frames("nfcorpus", split=split)
        if corpus_df is None:
            corpus_df = corpus
        per_split[split] = Split(topics, qrels)
    return corpus_df, per_split


def load_nfcorpus_split(split="test"):
    """
    Topics and qrels of a single NFCorpus split, for when the indexes are
    already built and the corpus is not needed.

    :return: Split(topics_df[qid,query], qrels_df[qid,docno,label])
    """
    _, topics_df, qrels_df = load_beir_as_frames("nfcorpus", split=split)
    return Split(topics_df, qrels_df)


def load_nfcorpus_corpus():
    """
    Just the documents, for the indexing step -- the corpus is the same
    for all three splits, so both indexes are built once.

    :return: corpus_df[docno,text]
    """
    corpus_df, _, _ = load_beir_as_frames("nfcorpus", split="test")
    return corpus_df



"""
if not pt.java.started():
    pt.java.init()

corpus = pt.get_dataset("irds:msmarco-passage")
queries_train = pt.get_dataset("irds:msmarco-passage/train")
queries_test1 = pt.get_dataset("irds:msmarco-passage/trec-dl-2019")
queries_test2 = pt.get_dataset("irds:msmarco-passage/trec-dl-2020")
queries_test3 = pt.get_dataset("irds:msmarco-passage-v2/trec-dl-2021")

for _ in corpus.get_corpus_iter():
    pass

queries_train.get_topics()
queries_train.get_qrels()
queries_test1.get_topics()
queries_test1.get_qrels()
queries_test2.get_topics()
queries_test2.get_qrels()
queries_test3.get_topics()
queries_test3.get_qrels()


datasets = [
    "arguana",
    "climate-fever",
    "cqadupstack",
    "dbpedia-entity",
    "fever",
    "fiqa",
    "hotpotqa",
    "msmarco",
    "nfcorpus",
    "nq",
    "quora",
    "scidocs",
    "scifact",
    "trec-covid",
    "webis-touche2020",
]


for dataset in datasets:

    url = (
        "https://public.ukp.informatik.tu-darmstadt.de/"
        f"thakur/BEIR/datasets/{dataset}.zip"
    )

    util.download_and_unzip(
        url,
        out_dir="./beir_datasets"
    )
"""
