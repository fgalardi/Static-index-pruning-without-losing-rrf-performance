"""
Zero-shot generalization experiment: apply the routing configurations,
trained on MS MARCO and left completely unchanged, to a set of BEIR
collections and report ranking effectiveness only.

Run from the project root:

    python experiments/run_zero_shot.py                 # all collections
    python experiments/run_zero_shot.py scifact fiqa    # a subset

Every stage is cached on disk, so an interrupted run resumes instead of
starting over: indexes are built only if missing, labels and features are
reloaded if already computed, and pt.Experiment reuses existing run files.

NOTE on the feature router: its features (idf statistics, clarity, nqc,
prf_idf) are corpus-dependent, so their distribution shifts between
collections. It is applied here without any re-fitting or re-scaling --
that is the point of the zero-shot setting, and any degradation should be
read with that in mind. The oracle is included precisely to tell apart
"the routers don't generalize" from "there was no routing headroom on this
collection to begin with".
"""
import os
import sys

import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.beir_collections import ZERO_SHOT_COLLECTIONS, Collection, load_beir_as_frames
from data.feature_extractor import BM25Context, features
from data.label_generator import generate_labels
from evaluation.evaluator import evaluator
from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.bm25_retriever import BM25Retriever

# Same margin used to build the MS MARCO labels, so the oracle means the
# same thing across all collections.
LABEL_EPSILON = 0.05

SUMMARY_PATH = "./results/zero_shot_summary.csv"


def load_or_build(path, build_fn):
    """Reads the parquet if it exists, otherwise builds and caches it."""
    if path.exists():
        print(f"  reusing {path}")
        return pd.read_parquet(path)
    print(f"  building {path}")
    df = build_fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def run_collection(name):
    print(f"\n=== {name} ===")
    col = Collection(name)
    col.ensure_dirs()

    corpus_df, topics_df, qrels_df = load_beir_as_frames(name)
    print(f"  {len(corpus_df)} documents, {len(topics_df)} queries")

    bm25 = BM25Retriever(col.bm25_index)
    dense = BiEncoderRetriever(col.flex_index)

    if not col.bm25_index.exists():
        print("  building BM25 index")
        bm25.build_index(corpus_df)
    if not col.flex_index.exists():
        print("  building dense index (slow)")
        dense.build_index(corpus_df)

    labeled = load_or_build(
        col.labels_path,
        lambda: generate_labels(topics_df, qrels_df, LABEL_EPSILON, bm25=bm25, biencoder=dense))
    features_df = load_or_build(
        col.features_path,
        lambda: features(labeled, BM25Context(col.bm25_index)))

    ev = evaluator(bm25=bm25, biencoder=dense)
    return ev.evaluate_rankings(features_df, qrels_df,
                                save_dir=str(col.runs_dir),
                                metrics_path=str(col.metrics_path))


def summarise(pivot, collection):
    """Per-query pivot -> one row per (collection, system, metric)."""
    return (pivot.mean()
                 .rename("value")
                 .reset_index()
                 .assign(collection=collection))


def main():
    names = sys.argv[1:] or ZERO_SHOT_COLLECTIONS

    summaries = []
    for name in names:
        try:
            summaries.append(summarise(run_collection(name), name))
        except Exception as e:
            # One broken collection shouldn't lose the others' results.
            print(f"  !! {name} failed: {e}")

    if not summaries:
        print("no collection completed")
        return

    table = pd.concat(summaries, ignore_index=True)
    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)
    table.to_csv(SUMMARY_PATH, index=False)
    print(f"\nsummary written to {SUMMARY_PATH}")

    for metric, block in table.groupby("measure"):
        print(f"\n=== {metric} ===")
        print(block.pivot(index="collection", columns="name", values="value").to_string())


if __name__ == "__main__":
    main()
