import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyterrier as pt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import (ID2LABEL, NON_FEATURE_COLUMNS, TARGET_MODES,
                                 build_target, encode_labels, feature_columns)

MODEL_TYPES = ("xgboost", "lightgbm", "logreg")

# Same artifacts/ tree the neural router writes into, so a single
# .gitignore line covers every generated model.
MODELS_DIR = Path("./artifacts/models")


def _build_model(model_type, target="hard", **params):
    """
    Imports are local so the module doesn't require every library to be
    installed -- lightgbm in particular is an optional extra
    (`pip install lightgbm`).

    With soft targets the tree models switch to their regressor form with a
    logistic objective: mathematically the same logistic fit, but trained
    against a continuous value in [0, 1] instead of a class. logreg has no
    such variant (sklearn classifiers need integer labels) and is rejected.
    """
    soft = target == "soft"

    if model_type == "xgboost":
        import xgboost as xgb
        if soft:
            return xgb.XGBRegressor(objective="reg:logistic", **params)
        return xgb.XGBClassifier(**params)

    if model_type == "lightgbm":
        import lightgbm as lgb
        if soft:
            return lgb.LGBMRegressor(objective="cross_entropy", **params)
        return lgb.LGBMClassifier(**params)

    if model_type == "logreg":
        if soft:
            raise ValueError("model_type='logreg' cannot take soft targets "
                             "(LogisticRegression requires integer labels)")
        # Unlike the tree models, a linear model needs the features on a
        # common scale (perplexity is in the hundreds, POS ratios are in
        # [0,1], idf around 10), and it cannot consume the NaNs that
        # clarity / nqc / prf_idf produce when they can't be computed for a
        # query. XGBoost and LightGBM handle those NaNs natively.
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(SimpleImputer(strategy="median"),
                             StandardScaler(),
                             LogisticRegression(max_iter=1000, **params))

    raise ValueError(f"Unknown model_type {model_type!r}, choose one of {MODEL_TYPES}")


class FeatureRouter:
    def __init__(self, model_type="xgboost", model_path=None, target="hard", **model_params):
        if target not in TARGET_MODES:
            raise ValueError(f"Unknown target {target!r}, choose one of {TARGET_MODES}")
        self.model_type = model_type
        self.target = target
        # joblib rather than XGBoost's save_model/load_model: those are
        # XGBoost-specific, LGBMClassifier has no equivalent, and the logreg
        # variant is a Pipeline whose fitted imputer/scaler statistics have
        # no native serialization at all. joblib round-trips all three.
        # One file per model type so the variants don't overwrite each other.
        self.model_path = str(model_path
                              or MODELS_DIR / f"feature_router_{model_type}_{target}.joblib")
        self.model = _build_model(model_type, target, **model_params)

    def train(self, train_dataset, labels):
        self.model.fit(train_dataset, labels)
        Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, self.model_path)
        return self.model

    def classifier(self):
        """Loads the model trained by main() from disk. Use this from any
        other file (evaluator.py etc.) -- no retraining needed."""
        self.model = joblib.load(self.model_path)
        return self.model

    def _features(self, df):
        return df.drop(columns=[c for c in NON_FEATURE_COLUMNS if c in df.columns])

    # The two target modes produce different sklearn objects -- a classifier
    # with predict_proba, or a regressor whose predict already IS the
    # probability. These two methods hide that difference so everything
    # else (transformer, evaluator, ensemble) has one interface to use.
    def proba_from_features(self, X):
        """P(semantic), as a 1-d array."""
        model = self.classifier()
        if self.target == "soft":
            return np.clip(model.predict(X), 0.0, 1.0)
        return model.predict_proba(X)[:, 1]

    def predict_from_features(self, X):
        if self.target == "soft":
            return (self.proba_from_features(X) > 0.5).astype(int)
        return self.classifier().predict(X)

    def predict_proba(self, df):
        """P(semantic). Useful for the ensemble / confidence-gated variants."""
        return self.proba_from_features(self._features(df))

    def transformer(self):
        self.classifier()   # load once, outside the lambda
        return pt.apply.generic(
            lambda df: df.assign(
                route=[ID2LABEL[int(p)] for p in self.predict_from_features(self._features(df))]
            )
        )


def main():
    parser = argparse.ArgumentParser(description="Train the feature-based query router")
    parser.add_argument("--model", default="xgboost", choices=MODEL_TYPES)
    parser.add_argument("--target", default="hard", choices=TARGET_MODES,
                        help="hard = 0/1 class from the label; soft = sigmoid of the "
                             "nDCG gap (not available for --model logreg)")
    args = parser.parse_args()

    features_df = pd.read_parquet("./features.parquet")

    X = features_df[feature_columns(features_df)]
    y = build_target(features_df, args.target)
    # Reporting always uses the hard classes, so the numbers stay
    # comparable across target modes.
    y_hard = encode_labels(features_df["label"])

    # Same split settings as evaluation/ablation.py (test_size=0.2,
    # random_state=42, stratified on the hard classes), so the numbers
    # printed below are directly comparable with the ablation baseline.
    X_train, X_test, y_train, _, _, y_hard_test = train_test_split(
        X, y, y_hard, test_size=0.2, random_state=42, stratify=y_hard)

    print(f"train: {(y_hard == 0).sum()} bm25 / {(y_hard == 1).sum()} semantic "
          f"(target={args.target})")

    router = FeatureRouter(args.model, target=args.target, random_state=42)
    router.train(X_train, y_train)
    print(f"model saved to {router.model_path}")

    y_pred = router.predict_from_features(X_test)
    print(confusion_matrix(y_hard_test, y_pred))
    # macro avg here is the honest number to watch on an imbalanced set
    # -- accuracy alone can look fine while one class is never predicted.
    print(classification_report(y_hard_test, y_pred, target_names=["bm25", "semantic"]))


if __name__ == "__main__":
    main()
