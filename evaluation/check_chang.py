import os
import sys
import pandas as pd
import pyterrier as pt
from pyterrier.measures import nDCG, RR

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.bm25_PISAretriever import BM25Retriever
from retrieval.biencoder_retriever import BiEncoderRetriever
from pruning.qualt5_pruning import documents_to_keep as qt5_keep

LEVELS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70)
DEPTH = 100          # nDCG@10 e RR@10 guardano solo i primi 10: 100 basta e va piu' veloce
OUT_DIR = "results"


def main():
    run_dev = "--dev" in sys.argv          # senza --dev fa solo DL19+20
    os.makedirs(OUT_DIR, exist_ok=True)

    names = ["0"] + [str(round(p * 100)) for p in LEVELS]
    bm25 = [BM25Retriever("index_pisa").retriever(DEPTH)] + \
           [BM25Retriever(f"index_pisa_qt5_{round(p * 100)}").retriever(DEPTH) for p in LEVELS]
    dense = [BiEncoderRetriever("my_index.flex").retriever(DEPTH)] + \
            [BiEncoderRetriever("my_index.flex", kept_docnos=qt5_keep(p)).retriever(DEPTH) for p in LEVELS]

    # DL19 + DL20 uniti, come in Chang et al. (97 query)
    dl = [pt.get_dataset(f"irds:msmarco-passage/trec-dl-{y}/judged") for y in (2019, 2020)]
    topics_dl = pd.concat([d.get_topics() for d in dl], ignore_index=True)
    qrels_dl = pd.concat([d.get_qrels() for d in dl], ignore_index=True)

    for label, systems in (("bm25", bm25), ("tasb", dense)):
        res = pt.Experiment(systems, topics_dl, qrels_dl, [nDCG@10], names=names)
        res.to_csv(f"{OUT_DIR}/chang_{label}_dl1920.csv", index=False)
        print(label, "DL19+20")
        print(res)

    if run_dev:
        dev = pt.get_dataset("irds:msmarco-passage/dev/small")
        topics_dev, qrels_dev = dev.get_topics(), dev.get_qrels()
        for label, systems in (("bm25", bm25), ("tasb", dense)):
            res = pt.Experiment(systems, topics_dev, qrels_dev, [RR@10], names=names)
            res.to_csv(f"{OUT_DIR}/chang_{label}_devsmall.csv", index=False)
            print(label, "dev small")
            print(res)


if __name__ == "__main__":
    main()