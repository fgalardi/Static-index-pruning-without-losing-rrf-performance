"""
Where should the router's decision threshold sit?

Both routers behave as "always semantic, with a handful of exceptions":
they send about 8% of the DL topics to BM25 and leave the rest to the dense
retriever. That is a consequence of argmax at 0.5 on probabilities fitted
against a 68/32 prior, not of a considered choice.

It matters because the gain of routing over always-semantic has a closed
form. Every query left with the dense retriever contributes nothing -- the
baseline would send it there anyway. The only queries that move the number
are the ones diverted to BM25, and each contributes exactly its nDCG
difference. So

    gain = sum over the diverted queries of (ndcg_bm25 - ndcg_semantic)

which is positive as long as more than half of the diverted queries are
genuine BM25 wins, i.e. as long as precision on the bm25 class stays above
0.5. Precision and recall trade off along the threshold, so the question is
simply where their product with the gap is largest.

This script sweeps that threshold on a tuning split and reports precision,
recall and gain at every point, then applies the best threshold to the
evaluation split.

No retrieval is re-run and no model is re-fitted. The gain is computed from
the ndcg_bm25 / ndcg_semantic columns label_generator already wrote, which
makes it the exact routing gain on those queries, not an estimate.

Two things to keep in mind when reading the output. The labelled parquets
exclude near-ties (|gap| <= epsilon), so the queries omitted are precisely
the ones that would contribute almost nothing either way; the gain per
query is therefore normalised over the labelled queries, not over the
original topic set. And a threshold tuned on the evaluation split itself
would be meaningless -- tune on dev, report on DL.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import LABEL2ID

DEV_LABELS = "./labeled_queries_dev.parquet"
TEST_LABELS = ["./labeled_queries_dl19.parquet", "./labeled_queries_dl20.parquet"]
TEST_FEATURES = ["./features_dl19.parquet", "./features_dl20.parquet"]


def sweep(proba_semantic, is_bm25, gap, thresholds):
    """One row per threshold.

    :param proba_semantic: P(semantic) from the router.
    :param is_bm25: boolean, the ground-truth label.
    :param gap: ndcg_bm25 - ndcg_semantic, per query.

    A query is diverted to BM25 when P(semantic) < threshold, so the
    threshold rises to divert more. 0.5 reproduces plain argmax.
    """
    proba_semantic = np.asarray(proba_semantic, dtype=float)
    is_bm25 = np.asarray(is_bm25, dtype=bool)
    gap = np.asarray(gap, dtype=float)
    n, n_bm25 = len(gap), int(is_bm25.sum())

    rows = []
    for threshold in thresholds:
        routed = proba_semantic < threshold
        n_routed = int(routed.sum())
        tp = int((routed & is_bm25).sum())
        gain = float(gap[routed].sum())
        rows.append({
            "threshold": threshold,
            "routed": n_routed,
            "routed_frac": n_routed / n if n else 0.0,
            "true_positives": tp,
            "false_positives": n_routed - tp,
            "precision": tp / n_routed if n_routed else float("nan"),
            "recall": tp / n_bm25 if n_bm25 else float("nan"),
            "gain_total": gain,
            "gain_per_query": gain / n if n else 0.0,
        })
    return pd.DataFrame(rows)


def oracle_gain(gap):
    """What a perfect threshold-free router would collect: every query the
    lexical retriever actually wins."""
    gap = np.asarray(gap, dtype=float)
    return float(gap[gap > 0].sum())


def _probabilities(router_kind, labels_df, features_df, encoder, head, model_type):
    if router_kind == "neural":
        from routing.neural_routing import NeuralRouter
        return NeuralRouter(encoder=encoder, head=head).predict_proba(
            labels_df["query"].tolist())
    from routing.feature_router import FeatureRouter
    if features_df is None:
        raise SystemExit("the feature router needs a features parquet for this split "
                         "(pass --dev-features / --test-features)")
    # Aligned on qid: the features file may be a subsample of the labels.
    merged = labels_df[["qid"]].merge(features_df, on="qid", how="inner")
    if len(merged) != len(labels_df):
        raise SystemExit(f"features cover {len(merged)} of {len(labels_df)} labelled "
                         f"queries; extract features for this split first")
    return FeatureRouter(model_type).predict_proba(merged)


def describe(name, row, oracle):
    share = f"{100 * row['gain_total'] / oracle:>5.1f}% of oracle" if oracle else "n/a"
    print(f"{name:<22} threshold {row['threshold']:.2f}   "
          f"routed {row['routed']:>4} ({row['routed_frac']:>5.1%})   "
          f"P {row['precision']:.3f}  R {row['recall']:.3f}   "
          f"gain/query {row['gain_per_query']:+.4f}   {share}")


def plot(dev_curve, threshold, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    top.plot(dev_curve["threshold"], dev_curve["precision"], label="precision (bm25)")
    top.plot(dev_curve["threshold"], dev_curve["recall"], label="recall (bm25)")
    top.axhline(0.5, ls="--", lw=1, color="grey")
    top.annotate("break-even: below this, diverting costs more than it gains",
                 xy=(dev_curve["threshold"].iloc[0], 0.5), fontsize=8,
                 va="bottom", color="grey")
    top.set_ylabel("precision / recall")
    top.legend()
    top.set_title("Routing threshold sweep (tuning split)")

    bottom.plot(dev_curve["threshold"], dev_curve["gain_per_query"], color="tab:green")
    bottom.axhline(0.0, ls="--", lw=1, color="grey")
    bottom.axvline(threshold, ls=":", lw=1, color="tab:red",
                   label=f"best = {threshold:.2f}")
    bottom.set_xlabel("threshold on P(semantic) — divert to BM25 below it")
    bottom.set_ylabel("nDCG gain per query\nvs always-semantic")
    bottom.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"\nwrote {path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--router", default="neural", choices=("neural", "feature"))
    parser.add_argument("--encoder", default="minilm")
    parser.add_argument("--head", default="mlp")
    parser.add_argument("--model", default="xgboost")
    parser.add_argument("--dev", default=DEV_LABELS,
                        help="tuning split (labels parquet)")
    parser.add_argument("--dev-features", default=None,
                        help="features parquet for the tuning split (feature router only)")
    parser.add_argument("--test", nargs="+", default=TEST_LABELS,
                        help="evaluation split(s) (labels parquet)")
    parser.add_argument("--test-features", nargs="+", default=TEST_FEATURES,
                        help="features parquet for the evaluation split (feature router only)")
    parser.add_argument("--dev-sample", type=int, default=0,
                        help="subsample the tuning split (0 = all)")
    parser.add_argument("--steps", type=int, default=97,
                        help="thresholds tried between 0.02 and 0.98")
    parser.add_argument("--out-prefix", default="./threshold_sweep")
    args = parser.parse_args()

    thresholds = np.linspace(0.02, 0.98, args.steps)

    def load(paths, feature_paths):
        labels = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
        features = None
        if args.router == "feature" and feature_paths:
            features = pd.concat([pd.read_parquet(p) for p in feature_paths],
                                 ignore_index=True)
        return labels, features

    dev, dev_features = load([args.dev], [args.dev_features] if args.dev_features else None)
    if args.dev_sample and args.dev_sample < len(dev):
        dev = dev.sample(n=args.dev_sample, random_state=42)
        if dev_features is not None:
            dev_features = dev_features[dev_features["qid"].isin(set(dev["qid"]))]
    test, test_features = load(args.test, args.test_features)

    print(f"tuning on {len(dev)} labelled queries, evaluating on {len(test)}\n")

    curves = {}
    for name, labels, features in (("dev", dev, dev_features), ("test", test, test_features)):
        proba = _probabilities(args.router, labels, features,
                               args.encoder, args.head, args.model)
        gap = (labels["ndcg_bm25"] - labels["ndcg_semantic"]).to_numpy()
        is_bm25 = (labels["label"].map(LABEL2ID) == LABEL2ID["bm25"]).to_numpy()
        curves[name] = (sweep(proba, is_bm25, gap, thresholds), oracle_gain(gap))

    dev_curve, dev_oracle = curves["dev"]
    test_curve, test_oracle = curves["test"]

    best = dev_curve.loc[dev_curve["gain_per_query"].idxmax()]
    argmax_row = dev_curve.iloc[(dev_curve["threshold"] - 0.5).abs().idxmin()]

    print("=" * 78)
    print("TUNING SPLIT")
    print("=" * 78)
    describe("argmax (0.5)", argmax_row, dev_oracle)
    describe("best threshold", best, dev_oracle)

    print("\n" + "=" * 78)
    print("EVALUATION SPLIT")
    print("=" * 78)
    at = lambda curve, t: curve.iloc[(curve["threshold"] - t).abs().idxmin()]
    describe("argmax (0.5)", at(test_curve, 0.5), test_oracle)
    describe("tuned threshold", at(test_curve, best["threshold"]), test_oracle)
    print("\nBest achievable on the evaluation split (an upper bound on what any "
          "threshold\ncould have done there, NOT a result -- it peeks at the labels):")
    describe("  oracle threshold", test_curve.loc[test_curve["gain_per_query"].idxmax()],
             test_oracle)

    dev_curve.to_csv(f"{args.out_prefix}_dev.csv", index=False)
    test_curve.to_csv(f"{args.out_prefix}_test.csv", index=False)
    print(f"\nwrote {args.out_prefix}_dev.csv and {args.out_prefix}_test.csv")
    plot(dev_curve, best["threshold"], f"{args.out_prefix}.png")


if __name__ == "__main__":
    main()
