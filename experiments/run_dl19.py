"""
Ranking evaluation of every routing configuration on TREC Deep Learning 2019.

DL'19 is the reporting set: unlike MS MARCO train/dev, whose qrels are
sparse and binary (~1 judged passage per query), it has deep graded
judgements, so nDCG@10 -- and the oracle derived from it -- are far more
trustworthy. Only 43 of its 200 topics are judged.

Needs, in this order:
    python data/label_generator.py dl19
    python data/feature_extractor.py --input ./labeled_queries_dl19.parquet \
        --output ./features_dl19.parquet --sample 0

Run from the project root:
    python experiments/run_dl19.py                       # without the LLM router
    python experiments/run_dl19.py --with-prompt-router  # loads Qwen3-32B
"""
import argparse
import os
import sys

import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.dataset_loader import load_msmarco_qrels
from data.feature_groups import TARGET_MODES
from data.label_generator import MSMARCO_DIR
from evaluation.evaluator import evaluator
from routing.feature_router import MODEL_TYPES, FeatureRouter
from routing.neural_routing import EMBEDDERS, HEADS, NeuralRouter

FEATURES = "./features_dl19.parquet"
QRELS = MSMARCO_DIR / "2019qrels-pass.txt"

DEFAULT_SYSTEMS = ["bm25", "biencoder", "rrf", "random",
                   "neural_router", "feature_router", "confidence_router", "oracle"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-prompt-router", action="store_true",
                        help="also evaluate the LLM router (loads Qwen3-32B on 2 GPUs)")
    # These must name variants that were actually trained: the artifact
    # file is keyed by the combination.
    parser.add_argument("--neural-encoder", default="minilm", choices=list(EMBEDDERS))
    parser.add_argument("--neural-head", default="logreg", choices=HEADS)
    parser.add_argument("--neural-target", default="hard", choices=TARGET_MODES)
    parser.add_argument("--feature-model", default="xgboost", choices=MODEL_TYPES)
    parser.add_argument("--feature-target", default="hard", choices=TARGET_MODES)
    args = parser.parse_args()

    # The topics frame carries the features (feature_router), the query text
    # (neural/prompt/confidence routers) and the label (oracle) all at once.
    topics = pd.read_parquet(FEATURES)
    # TREC-format qrels are space separated, unlike the MS MARCO .tsv ones.
    qrels = load_msmarco_qrels(QRELS, sep=r"\s+")
    print(f"{len(topics)} topics, {len(qrels)} judgements")

    systems = list(DEFAULT_SYSTEMS)
    if args.with_prompt_router:
        systems.append("prompt_router")

    ev = evaluator(
        neuralrouter=NeuralRouter(encoder=args.neural_encoder,
                                  head=args.neural_head,
                                  target=args.neural_target),
        featurerouter=FeatureRouter(args.feature_model, target=args.feature_target))
    pivot = ev.evaluate_rankings(topics, qrels,
                                 save_dir="./runs/dl19",
                                 metrics_path="./results_dl19_per_query.csv",
                                 only=systems)

    means = pivot.mean().rename("value").reset_index()
    for metric, block in means.groupby("measure"):
        print(f"\n=== {metric} ===")
        print(block.set_index("name")["value"].sort_values(ascending=False).to_string())

    means.to_csv("./results_dl19_summary.csv", index=False)
    print("\nwrote ./results_dl19_summary.csv and ./results_dl19_per_query.csv")


if __name__ == "__main__":
    main()
