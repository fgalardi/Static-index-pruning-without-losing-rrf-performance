import os, sys
import pyterrier as pt
from pyterrier.measures import nDCG

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.biencoder_minilm_retriever import BiEncoderRetriever as MiniLMRetriever
from pruning.qds_pruning import documents_to_keep as qds_keep

QDS_DIR = "/home/galardi/qds-index-pruning/indices_msmarco_all-MiniLM-L6-v2"

ds = pt.get_dataset("irds:msmarco-passage/dev/small")
topics, qrels = ds.get_topics(), ds.get_qrels()

systems, names = [MiniLMRetriever("my_minilm_index.flex").retriever(100)], ["full"]
for pruned in (0.10, 0.30, 0.50, 0.70):
    kept = qds_keep(pruned, indices_dir=QDS_DIR)
    systems.append(MiniLMRetriever("my_minilm_index.flex", kept_docnos=kept).retriever(100))
    names.append(f"keep{round((1 - pruned) * 100)}")

res = pt.Experiment(systems, topics, qrels, [nDCG@10], names=names)
res["retention"] = (res["nDCG@10"] / res["nDCG@10"].iloc[0] * 100).round(1)
print(res)