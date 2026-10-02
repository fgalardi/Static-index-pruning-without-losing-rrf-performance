import os
import sys
import pyterrier as pt
import pyterrier_alpha as pta
from pyterrier.measures import nDCG, R, RR

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.bm25_PISAretriever import BM25Retriever
from retrieval.biencoder_retriever import BiEncoderRetriever

DATASETS = {
    "dl19":   "irds:msmarco-passage/trec-dl-2019/judged",
    "dl20":   "irds:msmarco-passage/trec-dl-2020/judged",
    "dlhard": "irds:msmarco-passage/trec-dl-hard",
}
METRICS = [nDCG@10, R(rel=2)@1000, RR(rel=2)@10]


def evaluate(bm25, dense, tag, out_dir="results"):
    """bm25, dense: retriever PyTerrier. tag: 'full', 'pruned30', ..."""
    os.makedirs(out_dir, exist_ok=True)
    for name, irds in DATASETS.items():
        ds = pt.get_dataset(irds)
        topics, qrels = ds.get_topics(tokenise_query=False), ds.get_qrels()

        res_bm25 = bm25(topics)
        res_dense = dense(topics)
        res_rrf = pta.fusion.rr_fusion(res_bm25, res_dense, k=60, num_results=1000)

        perquery = pt.Experiment(
            [res_bm25, res_dense, res_rrf], topics, qrels, METRICS,
            names=[f"bm25_{tag}", f"dense_{tag}", f"rrf_{tag}"], perquery=True)
        perquery.to_csv(f"{out_dir}/{name}_{tag}_perquery.csv", index=False)
        print(name, tag)
        print(perquery.groupby(["name", "measure"])["value"].mean().unstack())


def main():
    bm25 = BM25Retriever("index_pisa").retriever(1000)
    dense = BiEncoderRetriever("my_index.flex").retriever(1000)
    evaluate(bm25, dense, tag="full")


if __name__ == "__main__":
    main()