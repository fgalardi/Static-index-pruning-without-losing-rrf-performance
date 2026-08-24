import os
import sys

import pandas as pd
import pyterrier as pt
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import ID2LABEL, NON_FEATURE_COLUMNS, encode_labels, feature_columns

# Relative to the project root (same convention as feature_extractor.py's
# "./features.parquet" and neural_routing.py's "./routing_model_neural"),
# i.e. run these scripts from ~/query_routing.
MODEL_PATH = "./feature_router_model.json"


class FeatureRouter:
    def __init__(self, model_path=MODEL_PATH, **xgb_params):
        self.model_path = model_path
        self.model = xgb.XGBClassifier(**xgb_params)

    def train(self, train_dataset, labels):
        self.model.fit(train_dataset, labels)
        self.model.save_model(self.model_path)
        return self.model

    def classifier(self):
        """Loads the model trained by main() from disk. Use this from any
        other file (evaluator.py etc.) -- no retraining needed."""
        self.model.load_model(self.model_path)
        return self.model

    def transformer(self):
        clf = self.classifier()
        return pt.apply.generic(
            lambda df: df.assign(
                route=[ID2LABEL[int(p)] for p in
                       clf.predict(df.drop(columns=[c for c in NON_FEATURE_COLUMNS if c in df.columns]))]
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

    router = FeatureRouter(random_state=42)
    router.train(X_train, y_train)
    print(f"model saved to {router.model_path}")

    y_pred = router.model.predict(X_test)
    print(confusion_matrix(y_test, y_pred))
    # macro avg here is the honest number to watch on an imbalanced set --
    # accuracy alone can look fine while one class is never predicted.
    print(classification_report(y_test, y_pred, target_names=["bm25", "semantic"]))


if __name__ == "__main__":
    main()
