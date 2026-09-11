"""
Rank-fusion of the gap router and the feature router.

Why these two and not all three: measured on the dev split, the two
transformer-based routers (neural and gap) agree at Spearman +0.70 -- they
read the same query text through the same kind of encoder, so combining
them adds nothing (their ensemble scored BELOW the gap router alone). The
feature router correlates with the gap router at only +0.18: it reads
corpus-dependent statistics -- idf, clarity, nqc, post-retrieval on the
BM25 result list -- which is a genuinely different view of the same
decision. That is the pair worth fusing, and it is the pair fused here.

    router          AUC (dev, non-tie)
    feature         0.581
    gap             0.579
    neural          0.563
    gap + feature   0.605      <- this module
    gap + neural    0.577
    all three       0.599

Equal weights are deliberate. For two predictors of comparable strength
that are nearly uncorrelated, equal weighting is already close to optimal:
with r ~ 0.26 each and a mutual correlation of 0.18, the combination gives
r = 0.34, i.e. AUC 0.610 -- which is the 0.605 measured. There is no margin
left in the weights, so a fitted stacker would add complexity and its own
selection problem for nothing.


CALIBRATION, and why it is not just a rank average
--------------------------------------------------
Averaging ranks computed within the evaluated set makes a query's score
depend on which other queries happen to be scored alongside it. A
threshold tuned on dev would then mean something different on test, and
the router would not be a per-query decision rule at all.

So each sub-router's score is mapped through its OWN empirical CDF,
estimated once on the training split and frozen in the artifact. Applying
it to a new query is a lookup into a stored array: the result is that
query's percentile among the training queries, independent of whatever
else is being evaluated. The two percentiles are averaged, and the
threshold is an absolute value in [0, 1].


    python -m routing.ensemble_router --divert 0.18      # fit and save
"""
import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyterrier as pt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import ID2LABEL, NON_FEATURE_COLUMNS
from routing.feature_router import MODEL_TYPES, FeatureRouter
from routing.neural_routing_reg import GapRouter

MODELS_DIR = Path("./artifacts/models")

# Fraction of queries to divert, i.e. where the threshold is placed. Three
# independent estimates put the useful operating point in the same narrow
# band: the Gaussian gain model peaks at 13% for an AUC of 0.585 and at 18%
# for 0.605; the top-k profile on dev goes flat after 20% and negative by
# 30%; and the gap router's own argmax was already diverting 17%.
DEFAULT_DIVERT = 0.18


class EnsembleRouter:
    """
    Percentile-averaged fusion of two routers with an absolute threshold.

    Loads like the other routers -- construct, then classifier() pulls the
    artifact from disk -- and exposes the same transformer() so it drops
    into evaluator.py beside the rest.
    """

    def __init__(self, model_path=None, gap_checkpoint=None, feature_model="xgboost",
                 threshold=None):
        self.model_path = str(model_path or MODELS_DIR / "ensemble_router.joblib")
        self.gaprouter = GapRouter(checkpoint=gap_checkpoint)
        self.featurerouter = FeatureRouter(feature_model)
        self._threshold = threshold
        self._cdf = None

    # -- calibration ------------------------------------------------------

    @staticmethod
    def _fit_cdf(scores):
        """The frozen score -> percentile map is just the sorted training
        scores; `_apply_cdf` turns a lookup into a percentile."""
        return np.sort(np.asarray(scores, dtype=np.float64))

    @staticmethod
    def _apply_cdf(sorted_train, scores):
        """
        Percentile of each score among the training scores, in [0, 1].
        Ties are resolved to the midpoint of the tied block so that a score
        equal to many training scores does not sit at either edge.
        """
        s = np.asarray(scores, dtype=np.float64)
        lo = np.searchsorted(sorted_train, s, side="left")
        hi = np.searchsorted(sorted_train, s, side="right")
        return ((lo + hi) / 2.0) / max(len(sorted_train), 1)

    # -- scoring ----------------------------------------------------------

    def _raw_scores(self, df):
        """
        Both sub-routers' scores, oriented so that HIGHER means "send this
        query to BM25".

        :param df: the features frame -- it carries `query` for the gap
            router and the feature columns for the other one, which is why
            the ensemble takes the whole frame rather than a query list.
        """
        queries = [str(q) for q in df["query"].tolist()]
        gap = np.asarray(self.gaprouter.predict_gap(queries), dtype=np.float64)
        # FeatureRouter.predict_proba returns P(semantic); flip it.
        feat = 1.0 - np.asarray(self.featurerouter.predict_proba(df), dtype=np.float64)
        return gap, feat

    def score(self, df):
        """Fused score in [0, 1]: the mean of the two frozen percentiles."""
        cdf = self.calibration()
        gap, feat = self._raw_scores(df)
        return 0.5 * (self._apply_cdf(cdf["gap"], gap)
                      + self._apply_cdf(cdf["feature"], feat))

    # -- fitting ----------------------------------------------------------

    def fit(self, train_df, dev_df, divert=DEFAULT_DIVERT):
        """
        :param train_df: features frame of the TRAINING split -- used only
            to freeze the two score->percentile maps. Nothing is trained
            here: both sub-routers are already fitted and are loaded as-is.
        :param dev_df: features frame of the dev split, used only to place
            the threshold so that `divert` of it goes to BM25.
        """
        gap, feat = self._raw_scores(train_df)
        self._cdf = {"gap": self._fit_cdf(gap), "feature": self._fit_cdf(feat)}

        dev_scores = self.score(dev_df)
        self._threshold = float(np.quantile(dev_scores, 1.0 - divert))
        print(f"  calibrated on {len(train_df)} training queries")
        print(f"  threshold {self._threshold:.4f} diverts "
              f"{(dev_scores > self._threshold).mean():.1%} of the {len(dev_df)} dev queries")

        Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"cdf": self._cdf, "threshold": self._threshold,
                     "feature_model": self.featurerouter.model_type,
                     "gap_checkpoint": str(self.gaprouter.checkpoint)},
                    self.model_path)
        print(f"ensemble saved to {self.model_path}")
        return self

    def calibration(self):
        if self._cdf is None:
            art = joblib.load(self.model_path)
            self._cdf = art["cdf"]
            if self._threshold is None:
                self._threshold = art["threshold"]
        return self._cdf

    @property
    def threshold(self):
        self.calibration()
        return self._threshold

    # -- the router API the evaluator expects -----------------------------

    def classifier(self):
        """Present for symmetry with the other routers: fails early if the
        artifact is missing, instead of halfway through an experiment."""
        self.calibration()
        return self

    def predict(self, df):
        return np.where(self.score(df) > self.threshold, 0, 1)

    def predict_proba(self, df):
        """P(semantic)-shaped, for the code paths that expect one. The fused
        score is a percentile, not a calibrated probability -- orderings and
        threshold sweeps are meaningful, the values are not."""
        p_bm25 = self.score(df)
        return np.column_stack([p_bm25, 1.0 - p_bm25])

    def route_batch(self, df):
        return [ID2LABEL[int(p)] for p in self.predict(df)]

    def transformer(self):
        self.calibration()
        return pt.apply.generic(lambda df: df.assign(route=self.route_batch(df)))


def main():
    parser = argparse.ArgumentParser(
        description="Freeze the ensemble's calibration and decision threshold")
    parser.add_argument("--train", default="./features.parquet",
                        help="features parquet of the training split; only its "
                             "score distribution is used")
    parser.add_argument("--dev", default="./features_dev.parquet",
                        help="features parquet of the dev split, where the "
                             "threshold is placed")
    parser.add_argument("--divert", type=float, default=DEFAULT_DIVERT,
                        help="fraction of dev queries the threshold should send "
                             "to BM25")
    parser.add_argument("--feature-model", default="xgboost", choices=MODEL_TYPES)
    parser.add_argument("--gap-checkpoint", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    train_df = pd.read_parquet(args.train)
    dev_df = pd.read_parquet(args.dev)
    for name, df in (("train", train_df), ("dev", dev_df)):
        missing = {"qid", "query"} - set(df.columns)
        if missing:
            raise SystemExit(f"the {name} frame has no {sorted(missing)} column(s); "
                             f"pass the FEATURES parquet, not the labels one")
    print(f"train {len(train_df)} queries, dev {len(dev_df)}")

    EnsembleRouter(model_path=args.out, gap_checkpoint=args.gap_checkpoint,
                   feature_model=args.feature_model).fit(train_df, dev_df, args.divert)


if __name__ == "__main__":
    main()
