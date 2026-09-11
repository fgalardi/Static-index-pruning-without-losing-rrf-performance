import argparse
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import pyterrier as pt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import (ID2LABEL, NON_FEATURE_COLUMNS, encode_labels,
                                 feature_columns)

MODEL_TYPES = ("xgboost", "lightgbm", "logreg")

# Same artifacts/ tree the neural router writes into, so a single
# .gitignore line covers every generated model.
MODELS_DIR = Path("./artifacts/models")


def _build_model(model_type, **params):
    """
    Imports are local so the module doesn't require every library to be
    installed -- lightgbm in particular is an optional extra
    (`pip install lightgbm`).

    Classifiers only: label_generator writes a discrete winner per query
    and that is the whole target. The soft variant (regressing a sigmoid of
    the nDCG gap) is gone -- epsilon already decides what counts as a
    near-tie, and near-ties never reach the model.
    """
    if model_type == "xgboost":
        import xgboost as xgb
        return xgb.XGBClassifier(**params)

    if model_type == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(**params)

    if model_type == "logreg":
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
    def __init__(self, model_type="xgboost", model_path=None, **model_params):
        self.model_type = model_type
        # joblib rather than XGBoost's save_model/load_model: those are
        # XGBoost-specific, LGBMClassifier has no equivalent, and the logreg
        # variant is a Pipeline whose fitted imputer/scaler statistics have
        # no native serialization at all. joblib round-trips all three.
        # One file per model type so the variants don't overwrite each other.
        self.model_path = str(model_path or MODELS_DIR / f"feature_router_{model_type}.joblib")
        self.model = _build_model(model_type, **model_params)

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

    def proba_from_features(self, X):
        """P(semantic), as a 1-d array."""
        return self.classifier().predict_proba(X)[:, 1]

    def predict_from_features(self, X):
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
    # This router weights nothing, so an exact tie enters at full weight
    # with a label decided by a tie-breaking convention rather than by the
    # data. It therefore wants a features file built from labels generated
    # WITH an epsilon filter, unlike the gap regressor, which wants the
    # ties. Hence the flag: the two formulations train on different files
    # and are compared on the same test set.
    parser.add_argument("--features", default="./features.parquet",
                        help="features parquet to fit on")
    args = parser.parse_args()

    # Fits on the whole feature set and reports nothing: evaluation belongs
    # to evaluation/evaluator.py, where every system is scored on the same
    # queries. The previous held-out split here was drawn from the training
    # pool, while the neural router reported on dev -- two different sets,
    # whose numbers looked comparable but weren't.
    features_df = pd.read_parquet(args.features)
    print(f"fitting on {args.features}: {len(features_df)} queries")

    X = features_df[feature_columns(features_df)]
    y = encode_labels(features_df["label"])
    print(f"train: {(y == 0).sum()} bm25 / {(y == 1).sum()} semantic")

    router = FeatureRouter(args.model, random_state=42)
    router.train(X, y)
    print(f"model saved to {router.model_path}")


if __name__ == "__main__":
    main()
