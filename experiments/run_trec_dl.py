"""
Ranking evaluation of every routing configuration on the TREC Deep Learning
tracks (2019 and/or 2020).

These are the reporting sets: unlike MS MARCO train/dev, whose qrels are
sparse and binary (~1 judged passage per query), they carry NIST deep-pooled
graded judgements, so nDCG@10 -- and the oracle derived from it -- are far
more trustworthy. dl19 has 43 judged topics, dl20 has 54.

Passing both evaluates them jointly. Keeping them separate is usually the
better choice: two independent sets agreeing is stronger evidence than one
larger pooled set, and per-set numbers stay comparable with published
results. Run it both ways -- the labels and features are per-set anyway.

There is no dl21+: TREC DL moved to MS MARCO v2 from 2021, a different
collection this index doesn't cover.

Needs, per set:
    python data/label_generator.py dl19 dl20
    python data/feature_extractor.py --input ./labeled_queries_dl19.parquet \
        --output ./features_dl19.parquet --sample 0
    (likewise for dl20)

Run from the project root:
    python experiments/run_trec_dl.py                        # dl19 only
    python experiments/run_trec_dl.py --sets dl19 dl20       # pooled
    python experiments/run_trec_dl.py --sets dl20 --neural-head mlp
"""
import argparse
import os
import sys

import pandas as pd
import pyterrier as pt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.dataset_loader import load_msmarco_qrels
from data.feature_groups import TARGET_MODES
from data.label_generator import MSMARCO_DIR
from evaluation.evaluator import evaluator
from routing.feature_router import MODELS_DIR, MODEL_TYPES, FeatureRouter
from routing.neural_routing import EMBEDDERS, HEADS, HEADS_DIR, NeuralRouter

# set -> (features parquet, qrels loader). dl19's qrels come from the shared
# disk in TREC format (space separated); dl20's from ir_datasets.
SETS = {
    "dl19": ("./features_dl19.parquet",
             lambda: load_msmarco_qrels(MSMARCO_DIR / "2019qrels-pass.txt", sep=r"\s+")),
    "dl20": ("./features_dl20.parquet",
             lambda: pt.get_dataset("irds:msmarco-passage/trec-dl-2020").get_qrels()),
}

DEFAULT_SYSTEMS = ["bm25", "biencoder", "rrf", "random",
                   "neural_router", "feature_router", "confidence_router", "oracle"]


def load_sets(names):
    topics = pd.concat([pd.read_parquet(SETS[n][0]) for n in names], ignore_index=True)
    qrels = pd.concat([SETS[n][1]() for n in names], ignore_index=True)
    # Pooling two sets only works if their query ids are disjoint; otherwise
    # pt.Experiment would silently mix judgements between them.
    if topics["qid"].duplicated().any():
        raise ValueError("duplicate qids across the selected sets")
    return topics, qrels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sets", nargs="+", default=["dl19"], choices=list(SETS),
                        help="evaluation set(s); passing several pools them")
    parser.add_argument("--with-prompt-router", action="store_true",
                        help="also evaluate the LLM router (loads Qwen3-32B on 2 GPUs)")
    # These must name variants that were actually trained: the artifact
    # file is keyed by the combination.
    parser.add_argument("--neural-encoder", default="minilm", choices=list(EMBEDDERS))
    parser.add_argument("--neural-head", default="logreg", choices=HEADS)
    parser.add_argument("--neural-target", default="hard", choices=TARGET_MODES)
    parser.add_argument("--feature-model", default="xgboost", choices=MODEL_TYPES)
    parser.add_argument("--feature-target", default="hard", choices=TARGET_MODES)
    parser.add_argument("--tag", default="",
                        help="artifact/results suffix, matching the --tag used when "
                             "training the routers (e.g. --tag silver). Keeps a variant "
                             "from overwriting the baseline's runs and CSVs.")
    args = parser.parse_args()

    suffix = f"_{args.tag}" if args.tag else ""
    tag = "_".join(args.sets) + suffix
    topics, qrels = load_sets(args.sets)
    print(f"{tag}: {len(topics)} topics, {len(qrels)} judgements")

    systems = list(DEFAULT_SYSTEMS)
    if args.with_prompt_router:
        systems.append("prompt_router")

    ev = evaluator(
        neuralrouter=NeuralRouter(
            encoder=args.neural_encoder, head=args.neural_head,
            target=args.neural_target,
            model_dir=HEADS_DIR / (f"routing_head_{args.neural_encoder}_"
                                   f"{args.neural_head}_{args.neural_target}{suffix}.joblib")),
        featurerouter=FeatureRouter(
            args.feature_model, target=args.feature_target,
            model_path=MODELS_DIR / (f"feature_router_{args.feature_model}_"
                                     f"{args.feature_target}{suffix}.joblib")))
    # Run files are per set combination: reusing dl19's runs for a pooled
    # dl19+dl20 evaluation would silently drop half the topics.
    pivot = ev.evaluate_rankings(topics, qrels,
                                 save_dir=f"./runs/{tag}",
                                 metrics_path=f"./results_{tag}_per_query.csv",
                                 only=systems)

    means = pivot.mean().rename("value").reset_index()
    for metric, block in means.groupby("measure"):
        print(f"\n=== {metric} ===")
        print(block.set_index("name")["value"].sort_values(ascending=False).to_string())

    means.to_csv(f"./results_{tag}_summary.csv", index=False)
    print(f"\nwrote ./results_{tag}_summary.csv and ./results_{tag}_per_query.csv")


if __name__ == "__main__":
    main()
