"""
How much of the label distribution is signal, and how much is an artifact
of the labelling rule?

data/label_generator.py assigns "semantic" when
    nDCG@10(semantic) > nDCG@10(bm25) + epsilon
and "bm25" otherwise. That `otherwise` silently absorbs three very
different situations:

  * both systems scored 0 -- neither retrieved the (usually single) judged
    relevant passage in its top 10. Labelled "bm25", but nothing was won:
    the routing decision for that query is arbitrary.
  * an exact non-zero tie -- both found it at the same rank. Also arbitrary.
  * a dense win smaller than epsilon -- deliberate cost-aware bias towards
    the cheap retriever, but worth quantifying.

Only genuine wins on either side carry a signal a classifier could learn.
If the arbitrary cases are a large share of the data, the achievable
macro-F1 is capped by the labelling, not by the model -- which changes how
the router results should be read.

The second half of the report looks at the margin: even among decidable
queries, if the dense retriever only ever wins by a hair, then perfect
routing would gain almost nothing, and the oracle will say so too.

Usage (needs a labelled parquet that carries the ndcg_* columns, i.e. one
produced after label_generator started keeping them):

    python experiments/label_diagnostics.py                        # train
    python experiments/label_diagnostics.py labeled_queries_dev.parquet
    python experiments/label_diagnostics.py path.parquet --sample 20000
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

EPSILON = 0.05
REQUIRED = ["ndcg_bm25", "ndcg_semantic", "label"]


def categorise(df, epsilon=EPSILON):
    """
    Mirrors Strategy A as specified: label is "bm25" iff
    nDCG(bm25) > nDCG(semantic) + epsilon, and "semantic" otherwise.
    The margin sits on the BM25 side, so every ambiguous case -- ties,
    0-0 pairs, and small BM25 wins -- ends up labelled "semantic".
    """
    bm25, semantic = df["ndcg_bm25"], df["ndcg_semantic"]
    diff = bm25 - semantic

    both_zero = (bm25 == 0) & (semantic == 0)
    exact_tie = (~both_zero) & (diff == 0)
    within_eps = (~both_zero) & (diff > 0) & (diff <= epsilon)
    semantic_win = (~both_zero) & (diff < 0)
    bm25_win = diff > epsilon

    return pd.Series(
        np.select(
            [both_zero, exact_tie, within_eps, semantic_win, bm25_win],
            ["both_zero", "exact_tie", "bm25_win_within_epsilon",
             "semantic_win", "bm25_win"],
            default="unclassified"),
        index=df.index, name="case")


def report(df, epsilon=EPSILON):
    n = len(df)
    case = categorise(df, epsilon)

    print(f"\n{n} queries\n")
    print("case breakdown")
    counts = case.value_counts()
    for name, count in counts.items():
        print(f"  {name:28s} {count:8d}  {count / n:6.1%}")

    arbitrary = case.isin(["both_zero", "exact_tie"]).sum()
    biased = (case == "bm25_win_within_epsilon").sum()
    decidable = n - arbitrary - biased

    print(f"\n  arbitrary (labelled semantic, nothing won) {arbitrary:8d}  {arbitrary / n:6.1%}")
    print(f"  labelled semantic by the epsilon margin    {biased:8d}  {biased / n:6.1%}")
    print(f"  genuinely decidable                        {decidable:8d}  {decidable / n:6.1%}")

    # Under Strategy A the margin protects BM25, so it is the "semantic"
    # class that absorbs every ambiguous case. How much of it is real?
    semantic_labelled = (df["label"] == "semantic").sum()
    real_semantic = (case == "semantic_win").sum()
    if semantic_labelled:
        print(f"\n  of the {semantic_labelled} queries labelled 'semantic', "
              f"{real_semantic} ({real_semantic / semantic_labelled:.1%}) are real dense wins")

    # What is actually at stake on the decidable queries?
    print("\nmargin |nDCG(semantic) - nDCG(bm25)| on decidable queries")
    decidable_mask = case.isin(["bm25_win", "semantic_win"])
    margins = (df.loc[decidable_mask, "ndcg_semantic"]
               - df.loc[decidable_mask, "ndcg_bm25"]).abs()
    if len(margins):
        for q in (0.25, 0.50, 0.75, 0.90):
            print(f"  p{int(q * 100):02d}  {margins.quantile(q):.4f}")
        print(f"  mean {margins.mean():.4f}")

    # Upper bound on what routing could buy: the oracle always takes the
    # better of the two, so this is the gain over always using BM25.
    oracle = df[["ndcg_bm25", "ndcg_semantic"]].max(axis=1).mean()
    print(f"\nmean nDCG@10   bm25 {df['ndcg_bm25'].mean():.4f}"
          f"   semantic {df['ndcg_semantic'].mean():.4f}"
          f"   oracle {oracle:.4f}")
    print(f"  oracle gain over bm25     {oracle - df['ndcg_bm25'].mean():+.4f}")
    print(f"  oracle gain over semantic {oracle - df['ndcg_semantic'].mean():+.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", nargs="?", default="./labeled_queries.parquet")
    parser.add_argument("--sample", type=int, default=None,
                        help="analyse a random subsample of this many queries")
    parser.add_argument("--epsilon", type=float, default=EPSILON)
    args = parser.parse_args()

    df = pd.read_parquet(args.parquet)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit(f"{args.parquet} lacks {missing}. Regenerate it with the current "
                 f"label_generator.py, which keeps the per-query nDCG columns.")

    df = df.dropna(subset=["ndcg_bm25", "ndcg_semantic"])
    if args.sample and len(df) > args.sample:
        df = df.sample(args.sample, random_state=42)

    report(df, args.epsilon)


if __name__ == "__main__":
    main()
