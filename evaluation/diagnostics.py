"""
Why don't the routers beat the bi-encoder?

Three possible explanations produce very different numbers, and the ranking
metrics in evaluator.py cannot tell them apart:

  (a) the models UNDERFIT / there is no learnable signal
      -> training accuracy is also at the class prior;
  (b) the models OVERFIT
      -> high training accuracy, prior-level held-out accuracy;
  (c) the signal exists in-domain but does not TRANSFER
      -> held-out MS MARCO accuracy is above the prior, DL'19/'20 is not.

This script measures all three, plus the reference points the ranking table
is missing: the majority-class baseline, the shuffled-target control (what
"no signal at all" scores on this data), the spread of the predicted
probabilities, and whether routing errors land on expensive or cheap
queries.

Nothing here is retrained into artifacts/ -- the models fitted for the
held-out splits are throwaway.

    python evaluation/diagnostics.py --feature-model xgboost --neural-head mlp
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import encode_labels, feature_columns
from routing.feature_router import MODEL_TYPES, FeatureRouter, _build_model
from routing.neural_routing import EMBEDDERS, EMBEDDINGS_DIR, HEADS, NeuralRouter
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

TRAIN_FEATURES = "./features.parquet"
TEST_FEATURES = ["./features_dl19.parquet", "./features_dl20.parquet"]
TRAIN_QUERIES = "./labeled_queries.parquet"
DEV_QUERIES = "./labeled_queries_dev.parquet"

SEED = 42


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# --------------------------------------------------------------------------
# reference points
# --------------------------------------------------------------------------

def prior_row(name, y):
    """
    The two numbers every accuracy in this project has to be read against.

    majority: accuracy of the constant predictor "always semantic".
    F1(sem):  its F1 on the positive class, 2p/(1+p) with p the prevalence.
              Note how high this is even for a model that has learnt nothing
              -- which is exactly why F1(sem) alone is not evidence of skill.
    """
    y = np.asarray(y)
    p = float((y == 1).mean())
    print(f"{name:<26}{len(y):>9}{p:>12.3f}{max(p, 1 - p):>12.3f}{2 * p / (1 + p):>12.3f}")
    return p


def score(y_true, y_pred):
    return (accuracy_score(y_true, y_pred),
            f1_score(y_true, y_pred, average="macro"),
            f1_score(y_true, y_pred, pos_label=0, zero_division=0))


def report(label, y_true, y_pred, prior):
    """`lift` is what actually matters: accuracy above the constant predictor."""
    acc, macro, f1_bm25 = score(y_true, y_pred)
    baseline = max(prior, 1 - prior)
    pred_sem = float(np.mean(np.asarray(y_pred) == 1))
    print(f"{label:<26}{acc:>10.3f}{acc - baseline:>+10.3f}{macro:>10.3f}"
          f"{f1_bm25:>10.3f}{pred_sem:>12.3f}")


def proba_report(label, proba):
    """
    A model that has learnt nothing returns the prior for every query, so its
    probabilities collapse into a narrow band. The interesting column is
    `|p-.5|<.05`: the share of queries the model is essentially refusing to
    decide.
    """
    p = np.asarray(proba, dtype=float)
    print(f"{label:<26}{p.min():>9.3f}{np.percentile(p, 5):>9.3f}"
          f"{np.percentile(p, 50):>9.3f}{np.percentile(p, 95):>9.3f}"
          f"{p.max():>9.3f}{p.std():>9.3f}{float(np.mean(np.abs(p - 0.5) < 0.05)):>12.3f}")


# --------------------------------------------------------------------------
# 1. feature router
# --------------------------------------------------------------------------

def diagnose_feature_router(args, test_df):
    section("FEATURE ROUTER")

    train_df = pd.read_parquet(TRAIN_FEATURES)
    cols = feature_columns(train_df)
    X, y = train_df[cols], encode_labels(train_df["label"]).to_numpy()
    # Same columns, same order: a silent column mismatch between train and
    # test would look exactly like a generalisation failure.
    missing = [c for c in cols if c not in test_df.columns]
    if missing:
        raise SystemExit(f"test set is missing feature columns: {missing}")
    X_test, y_test = test_df[cols], encode_labels(test_df["label"]).to_numpy()

    print(f"\n{'set':<26}{'n':>9}{'P(semantic)':>12}{'majority':>12}{'F1(sem)':>12}")
    prior_train = prior_row("msmarco train", y)
    prior_test = prior_row("dl19+dl20", y_test)

    X_tr, X_ho, y_tr, y_ho = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)

    fitted = _build_model(args.feature_model, "hard", random_state=SEED).fit(X_tr, y_tr)

    # Control: identical model, identical features, labels destroyed. Its
    # held-out accuracy is what "no signal whatsoever" scores here, and any
    # real model has to beat it by more than the gap between the two.
    rng = np.random.default_rng(SEED)
    shuffled = _build_model(args.feature_model, "hard", random_state=SEED).fit(
        X_tr, rng.permutation(y_tr))

    saved = FeatureRouter(args.feature_model, target=args.feature_target)

    print(f"\n{'':<26}{'accuracy':>10}{'lift':>10}{'macroF1':>10}{'F1(bm25)':>10}{'pred=sem':>12}")
    report("fit 80% -> same 80%", y_tr, fitted.predict(X_tr), prior_train)
    report("fit 80% -> held-out 20%", y_ho, fitted.predict(X_ho), prior_train)
    report("shuffled -> held-out 20%", y_ho, shuffled.predict(X_ho), prior_train)
    report("saved model -> dl19+dl20", y_test, saved.predict_from_features(X_test), prior_test)

    print(f"\nP(semantic) spread")
    print(f"{'':<26}{'min':>9}{'p5':>9}{'p50':>9}{'p95':>9}{'max':>9}{'sd':>9}{'|p-.5|<.05':>12}")
    proba_report("held-out 20%", fitted.predict_proba(X_ho)[:, 1])
    proba_report("dl19+dl20", saved.proba_from_features(X_test))

    importances(saved.classifier(), cols)


def importances(model, cols, top=15):
    """
    Gain-based importance sums to 1, so 1/n_features is the value every
    feature would get if the model spread its splits uniformly. Printed as a
    reference line: features near it carry no more weight than chance.
    """
    values = getattr(model, "feature_importances_", None)
    if values is None:
        final = getattr(model, "steps", [(None, None)])[-1][1]
        coef = getattr(final, "coef_", None)
        if coef is None:
            print("\n(no feature importances available for this model type)")
            return
        values = np.abs(coef).ravel()
    order = np.argsort(values)[::-1][:top]
    print(f"\ntop {top} features (uniform reference = {1 / len(cols):.4f})")
    for i in order:
        print(f"  {cols[i]:<28}{values[i]:>9.4f}")


# --------------------------------------------------------------------------
# 2. neural router
# --------------------------------------------------------------------------

def diagnose_neural_router(args, test_df):
    section("NEURAL ROUTER")

    router = NeuralRouter(encoder=args.neural_encoder, head=args.neural_head,
                          target=args.neural_target)
    head = router.classifier()

    train_df = pd.read_parquet(TRAIN_QUERIES)
    y_train = encode_labels(train_df["label"]).to_numpy()
    X_train = router.embed(train_df["query"],
                           str(EMBEDDINGS_DIR / f"query_emb_{args.neural_encoder}_train.npy"))

    # MS MARCO dev: same distribution as training, disjoint queries, tens of
    # thousands of them. This is the low-variance in-domain generalisation
    # estimate the 87 DL topics cannot give, and the measurement that
    # separates "no signal" from "signal that doesn't transfer".
    dev_df = pd.read_parquet(DEV_QUERIES)
    if args.dev_sample and len(dev_df) > args.dev_sample:
        dev_df = dev_df.sample(args.dev_sample, random_state=SEED)
    y_dev = encode_labels(dev_df["label"]).to_numpy()
    X_dev = router.embed(dev_df["query"],
                         str(EMBEDDINGS_DIR / f"query_emb_{args.neural_encoder}_dev.npy")
                         if not args.dev_sample else None)

    y_test = encode_labels(test_df["label"]).to_numpy()
    X_test = router.embed(test_df["query"])

    print(f"\n{'set':<26}{'n':>9}{'P(semantic)':>12}{'majority':>12}{'F1(sem)':>12}")
    prior_train = prior_row("msmarco train", y_train)
    prior_dev = prior_row("msmarco dev", y_dev)
    prior_test = prior_row("dl19+dl20", y_test)

    print(f"\n{'':<26}{'accuracy':>10}{'lift':>10}{'macroF1':>10}{'F1(bm25)':>10}{'pred=sem':>12}")
    report("train (in-sample)", y_train, head.predict(X_train), prior_train)
    report("msmarco dev", y_dev, head.predict(X_dev), prior_dev)
    report("dl19+dl20", y_test, head.predict(X_test), prior_test)

    print(f"\nP(semantic) spread")
    print(f"{'':<26}{'min':>9}{'p5':>9}{'p50':>9}{'p95':>9}{'max':>9}{'sd':>9}{'|p-.5|<.05':>12}")
    proba_report("msmarco dev", head.predict_proba(X_dev)[:, 1])
    proba_report("dl19+dl20", head.predict_proba(X_test)[:, 1])

    return head.predict(X_test)


# --------------------------------------------------------------------------
# 3. what the errors actually cost
# --------------------------------------------------------------------------

def diagnose_cost(test_df, predictions):
    """
    Accuracy counts every query equally; nDCG does not. A router can sit
    below the majority baseline on accuracy and still gain nDCG, if its
    mistakes fall on queries where the two retrievers are nearly tied.
    This checks whether that is what is happening.
    """
    section("COST OF THE ROUTING ERRORS (dl19+dl20)")

    # feature_extractor only carries through the columns it was given: if the
    # dl19/dl20 feature files were built before label_generator started
    # keeping the per-query nDCG, they won't have them.
    if not {"ndcg_bm25", "ndcg_semantic"} <= set(test_df.columns):
        print("\nskipped: features_dl19/dl20.parquet have no ndcg_bm25 / ndcg_semantic "
              "columns.\nMerge them in from labeled_queries_dl19/dl20.parquet on qid, "
              "or re-run\nthe feature extractor on the current labelled files.")
        return

    gap = (test_df["ndcg_semantic"] - test_df["ndcg_bm25"]).to_numpy()
    y_true = encode_labels(test_df["label"]).to_numpy()
    best = np.maximum(test_df["ndcg_bm25"], test_df["ndcg_semantic"]).mean()

    print(f"\n{'':<26}{'n':>9}{'mean |gap|':>12}")
    for name, pred in predictions.items():
        pred = np.asarray(pred)
        ok = pred == y_true
        print(f"{name + ' correct':<26}{ok.sum():>9}{np.abs(gap[ok]).mean():>12.4f}")
        print(f"{name + ' wrong':<26}{(~ok).sum():>9}"
              f"{(np.abs(gap[~ok]).mean() if (~ok).any() else float('nan')):>12.4f}")

    # How much of the oracle's advantage rests on queries whose gap is small
    # enough to be judgement noise rather than a real difference in quality.
    print(f"\noracle mean nDCG@10 = {best:.4f}, "
          f"always-semantic = {test_df['ndcg_semantic'].mean():.4f}, "
          f"always-bm25 = {test_df['ndcg_bm25'].mean():.4f}")
    for threshold in (0.05, 0.10, 0.20, 0.30):
        share = float(np.mean(np.abs(gap) < threshold))
        # Oracle gain contributed by queries below the threshold, as a share
        # of the total oracle gain over always-semantic.
        gain = np.maximum(gap, 0.0)
        below = gain[np.abs(gap) < threshold].sum()
        total = gain.sum()
        print(f"  |gap| < {threshold:.2f}: {share:>6.1%} of queries, "
              f"{(below / total if total else 0):>6.1%} of the oracle's gain over always-semantic")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feature-model", default="xgboost", choices=MODEL_TYPES)
    parser.add_argument("--feature-target", default="hard")
    parser.add_argument("--neural-encoder", default="minilm", choices=list(EMBEDDERS))
    parser.add_argument("--neural-head", default="mlp", choices=HEADS)
    parser.add_argument("--neural-target", default="hard")
    parser.add_argument("--dev-sample", type=int, default=0,
                        help="subsample MS MARCO dev to this many queries (0 = all). "
                             "Only worth setting if encoding dev is slow.")
    parser.add_argument("--skip-neural", action="store_true")
    parser.add_argument("--skip-feature", action="store_true")
    args = parser.parse_args()

    test_df = pd.concat([pd.read_parquet(p) for p in TEST_FEATURES], ignore_index=True)
    print(f"evaluation set: {len(test_df)} labelled topics from dl19+dl20")

    predictions = {}
    if not args.skip_feature:
        diagnose_feature_router(args, test_df)
        saved = FeatureRouter(args.feature_model, target=args.feature_target)
        cols = feature_columns(pd.read_parquet(TRAIN_FEATURES))
        predictions["feature"] = saved.predict_from_features(test_df[cols])
    if not args.skip_neural:
        predictions["neural"] = diagnose_neural_router(args, test_df)

    if predictions:
        diagnose_cost(test_df, predictions)


if __name__ == "__main__":
    main()
