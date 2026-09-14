"""
Zero-shot generalization experiment: apply the routing configurations,
trained on NFCorpus and left completely unchanged, to a set of BEIR
collections and report ranking effectiveness only.

NFCorpus itself is not a target -- it is what the routers were trained on.
It is still runnable by name to produce the in-domain reference row the
transfer numbers are read against; see data.beir_collections.

Of the three routers here, the two text-only ones carry the zero-shot claim
most cleanly: neural_router and finetuned_router see nothing but the query
string, so there is genuinely nothing collection-specific left in them. The
feature router is the awkward case -- see the NOTE below.

Run from the project root:

    python experiments/run_zero_shot.py                          # every target
    python experiments/run_zero_shot.py --only scifact fiqa      # a subset
    python experiments/run_zero_shot.py --only nfcorpus          # in-domain row
    python experiments/run_zero_shot.py --neural-head mlp        # pick the trained variant
    python experiments/run_zero_shot.py \
        --finetuned-checkpoint ./artifacts/finetuned/router_distilbert_e2e_L4.pt

Every stage is cached on disk, so an interrupted run resumes instead of
starting over: indexes are built only if missing, labels and features are
reloaded if already computed, and pt.Experiment reuses existing run files.

NOTE on the feature router: its features (idf statistics, clarity, nqc,
prf_idf) are corpus-dependent, so their distribution shifts between
collections. It is applied here without any re-fitting or re-scaling --
that is the point of the zero-shot setting, and any degradation should be
read with that in mind.

There is no oracle here, and therefore no labels: labelling exists only to
define the oracle and the routing-accuracy figures, neither of which is
reported in this experiment. Two consequences, both good ones:

  * no epsilon filter, so every collection is evaluated on its FULL test
    query set rather than on the queries that survived the near-tie band;
  * no label-generation pass, which was the single slowest stage of the
    pipeline.

What this costs, and it is worth stating rather than discovering later: with
no oracle column there is no per-collection ceiling, so a router that fails
to beat its two arms on a collection cannot be distinguished here from one
that had nothing to win. This table answers "does the routing decision
transfer", not "how much was on the table" -- the latter is
evaluation/routing_ceiling.py's question.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.beir_collections import (ALL_COLLECTIONS, ZERO_SHOT_COLLECTIONS,
                                   Collection, load_beir_as_frames)
from data.feature_extractor import BM25Context, features
from evaluation.evaluator import evaluator
from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.bm25_retriever import BM25Retriever
from routing.feature_router import MODEL_TYPES, FeatureRouter
from routing.neural_routing import EMBEDDERS, HEADS, NeuralRouter
from routing.neural_routing_full import FineTunedRouter

# The three routers under test, plus the three reference systems needed to
# read their numbers at all: a router's nDCG means nothing without the two
# arms it is choosing between, and RRF is the alternative way of using both.
# No oracle (it needs labels) and no prompt router (it needs an LLM).
ZERO_SHOT_SYSTEMS = ["bm25", "biencoder", "rrf",
                     "neural_router", "finetuned_router", "feature_router"]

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


def run_collection(name, neuralrouter, finetunedrouter, featurerouter, systems):
    """
    :param neuralrouter/finetunedrouter/featurerouter: built once by main()
        and reused for every collection. They are trained on NFCorpus and
        applied unchanged -- that is what makes this zero-shot -- so there is
        nothing collection-specific about them, unlike the retrievers.

        finetunedrouter is loaded lazily on first use, and the decision
        threshold it applies is the one stored in its checkpoint, i.e. the
        one tuned on the NFCorpus dev split. That is deliberate: re-tuning it
        per collection would need that collection's labels and would stop
        being zero-shot. It does mean a transferred operating point is part
        of what is being tested here, not just a transferred ranking of
        queries -- the two can fail independently.
    """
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

    # Features for the whole test set: no labels, so no near-tie filtering
    # and no queries dropped. The neural router only needs `query`, but both
    # read from the same frame so they see exactly the same topics.
    features_df = load_or_build(
        col.features_path,
        lambda: features(topics_df, BM25Context(col.bm25_index)))

    ev = evaluator(bm25=bm25, biencoder=dense,
                   neuralrouter=neuralrouter, finetunedrouter=finetunedrouter,
                   featurerouter=featurerouter)
    # `only` is mandatory here: evaluate_rankings defaults to every system,
    # which includes the prompt router -- that would load an LLM once per
    # collection.
    return ev.evaluate_rankings(features_df, qrels_df,
                                save_dir=str(col.runs_dir),
                                metrics_path=str(col.metrics_path),
                                only=systems)


def summarise(pivot, collection):
    """Per-query pivot -> one row per (collection, system, metric)."""
    return (pivot.mean()
                 .rename("value")
                 .reset_index()
                 .assign(collection=collection))


def main():
    parser = argparse.ArgumentParser(
        description="Zero-shot evaluation of the routers on BEIR collections")
    # default is the targets, choices allows the training collection too:
    # asking for the in-domain row is explicit, averaging it in is impossible.
    parser.add_argument("--only", nargs="+", default=ZERO_SHOT_COLLECTIONS,
                        choices=ALL_COLLECTIONS,
                        help="collections to run (default: every zero-shot target). "
                             "The training collection is accepted by name, for the "
                             "in-domain reference row, but is never part of the "
                             "default set")
    parser.add_argument("--systems", nargs="+", default=ZERO_SHOT_SYSTEMS,
                        help="systems to evaluate; 'oracle' and 'prompt_router' "
                             "are unavailable here (no labels, no LLM)")
    # Must name variants that were actually trained: the artifact file under
    # artifacts/ is keyed by the combination, and a wrong default here fails
    # with FileNotFoundError only once the first collection is indexed.
    parser.add_argument("--neural-encoder", default="minilm", choices=list(EMBEDDERS))
    parser.add_argument("--neural-head", default="mlp", choices=HEADS)
    parser.add_argument("--finetuned-checkpoint", default=None,
                        help="checkpoint for the end-to-end fine-tuned router "
                             "(default: artifacts/finetuned/router_distilbert_e2e.pt). "
                             "Name the one the thesis reports, or the default silently "
                             "evaluates a different system from the in-domain table")
    parser.add_argument("--feature-model", default="xgboost", choices=MODEL_TYPES)
    args = parser.parse_args()

    neuralrouter = NeuralRouter(encoder=args.neural_encoder, head=args.neural_head)
    finetunedrouter = FineTunedRouter(checkpoint=args.finetuned_checkpoint)
    featurerouter = FeatureRouter(args.feature_model)
    # Fail now, before spending half an hour on dense indexes, if the
    # requested artifacts don't exist. Unlike evaluator.py this raises instead
    # of dropping the system: there the run is one table with several routers
    # in it, here a missing checkpoint would quietly turn the whole experiment
    # into one about the other routers.
    neuralrouter.classifier()
    featurerouter.classifier()
    if not finetunedrouter.checkpoint.exists():
        raise SystemExit(f"no fine-tuned checkpoint at {finetunedrouter.checkpoint} "
                         f"-- pass --finetuned-checkpoint")

    summaries = []
    for name in args.only:
        try:
            pivot = run_collection(name, neuralrouter, finetunedrouter,
                                   featurerouter, args.systems)
            summaries.append(summarise(pivot, name))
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
