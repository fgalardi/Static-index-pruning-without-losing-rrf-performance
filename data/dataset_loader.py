import pyterrier as pt
from beir import util
from beir.datasets.data_loader import GenericDataLoader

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

     