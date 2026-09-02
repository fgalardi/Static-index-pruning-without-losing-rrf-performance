import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import pyterrier as pt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import ID2LABEL, NON_FEATURE_COLUMNS, encode_labels, feature_columns

MODEL_TYPES = ("xgboost", "lightgbm", "logreg")

# Same artifacts/ tree the neural router writes into, so a single
# .gitignore line covers every generated model.
MODELS_DIR = Path("./artifacts/models")


def _build_model(model_type, **params):
    """Imports are local so the module doesn't require every library to be
    installed -- lightgbm in particular is an optional extra
    (`pip install lightgbm`)."""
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

    def predict_proba(self, df):
        """P(semantic). Useful for the ensemble / confidence-gated variants."""
        return self.classifier().predict_proba(self._features(df))[:, 1]

    def transformer(self):
        clf = self.classifier()
        return pt.apply.generic(
            lambda df: df.assign(
                route=[ID2LABEL[int(p)] for p in clf.predict(self._features(df))]
            )
        )


def main():
    features_df = pd.read_parquet("./features.parquet")

    X = features_df[feature_columns(features_df)]
    y = encode_labels(features_df["label"])

    # Same split settings as evaluation/ablation.py (test_size=0.2,
    # random_state=42, stratified), so the numbers printed below are
    # directly comparable with the ablation baseline.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print(f"train: {(y_train == 0).sum()} bm25 / {(y_train == 1).sum()} semantic")

    # Add "logreg" here to include the linear baseline, or "lightgbm" once
    # it is installed.
    for model_type in ("xgboost",):
        print(f"\n=== {model_type} ===")
        router = FeatureRouter(model_type, random_state=42)
        router.train(X_train, y_train)
        print(f"model saved to {router.model_path}")

        y_pred = router.model.predict(X_test)
        print(confusion_matrix(y_test, y_pred))
        # macro avg here is the honest number to watch on an imbalanced set
        # -- accuracy alone can look fine while one class is never predicted.
        print(classification_report(y_test, y_pred, target_names=["bm25", "semantic"]))


if __name__ == "__main__":
    main()
