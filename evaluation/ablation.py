"""
Leave-one-group-out feature ablation for the XGBoost query router.

For each feature group (lexical, syntactic, semantic, structural, lm_based,
post_retrieval -- see FEATURE_GROUPS in data/feature_extractor.py) this
retrains a fresh XGBClassifier with that group's columns removed and
compares it against a baseline trained on all features, on a SINGLE
held-out split shared by every configuration (no k-fold, as requested).

The contribution of a group is defined as:

    contribution = baseline_score - score_without_group

Positive contribution -> removing the group hurt performance (the group is
useful). Negative contribution -> removing the group helped (the group may
be noise / redundant).

This never touches routing/feature_router.py's saved model file
(query_routing/feature_router_model.json) or its train()/classifier()
disk round-trip: every model here is trained fresh, in memory only, so
ablation runs never clobber the production model.
"""
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import FEATURE_GROUPS, encode_labels, feature_columns
from routing.feature_router import _build_model

METRIC_FUNCTIONS = {"f1": f1_score, "accuracy": accuracy_score}


class AblationStudy:
    def __init__(self, features_df: pd.DataFrame, test_size=0.2, random_state=42, metric="f1",
                 model_type="xgboost"):
        if metric not in METRIC_FUNCTIONS:
            raise ValueError(f"Unknown metric '{metric}', choose one of {list(METRIC_FUNCTIONS)}")
        self.metric_name = metric
        self.metric_fn = METRIC_FUNCTIONS[metric]
        self.random_state = random_state
        self.model_type = model_type

        feature_cols = feature_columns(features_df)
        configured_features = {f for group in FEATURE_GROUPS.values() for f in group}
        missing = configured_features - set(feature_cols)
        if missing:
            print(f"[ablation] warning: these configured features aren't in the dataset yet "
                 f"and will be skipped in every group: {sorted(missing)}")

        ungrouped = set(feature_cols) - configured_features
        if ungrouped:
            print(f"[ablation] note: these features aren't part of any group, so they stay in "
                 f"every configuration and are never ablated: {sorted(ungrouped)}")

        X = features_df[feature_cols]
        y = encode_labels(features_df["label"])
        # Single split, reused (with different columns dropped) for every
        # configuration, so all of them are compared on the exact same
        # train/test queries.
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y)

    def _fit_and_score(self, X_train, X_test):
        # Built through feature_router's own factory so the ablation always
        # reflects the router as actually trained, whichever model type is
        # selected.
        # Hard targets only: the ablation compares feature groups by
        # classification metrics, so a regressor's continuous output would
        # not fit metric_fn.
        model = _build_model(self.model_type, "hard", random_state=self.random_state)
        model.fit(X_train, self.y_train)
        y_pred = model.predict(X_test)
        return self.metric_fn(self.y_test, y_pred)

    def run(self) -> pd.DataFrame:
        self.baseline_score_ = self._fit_and_score(self.X_train, self.X_test)
        print(f"[ablation] baseline ({self.metric_name}, all {self.X_train.shape[1]} features): "
             f"{self.baseline_score_:.4f}")

        rows = []
        for group, group_features in FEATURE_GROUPS.items():
            cols_to_drop = [c for c in group_features if c in self.X_train.columns]
            if not cols_to_drop:
                print(f"[ablation] group '{group}': no known columns present, skipping")
                continue

            X_train_reduced = self.X_train.drop(columns=cols_to_drop)
            X_test_reduced = self.X_test.drop(columns=cols_to_drop)
            score = self._fit_and_score(X_train_reduced, X_test_reduced)
            contribution = self.baseline_score_ - score

            rows.append({
                "group": group,
                "n_features_dropped": len(cols_to_drop),
                f"{self.metric_name}_without_group": score,
                "contribution": contribution,
            })
            print(f"[ablation] group '{group}' ({len(cols_to_drop)} features dropped): "
                 f"{self.metric_name}={score:.4f}  contribution={contribution:+.4f}")

        self.results_ = pd.DataFrame(rows).sort_values("contribution", ascending=False).reset_index(drop=True)
        return self.results_

    def plot(self, save_path=None, show=True):
        if not hasattr(self, "results_"):
            raise RuntimeError("Call run() before plot()")
        df = self.results_.sort_values("contribution")
        colors = ["#2ca02c" if c >= 0 else "#d62728" for c in df["contribution"]]

        plt.figure(figsize=(8, 5))
        plt.barh(df["group"], df["contribution"], color=colors)
        plt.axvline(0, color="black", linewidth=0.8)
        plt.xlabel(f"Contribution to {self.metric_name} (baseline - score without group)")
        plt.title("Feature group ablation")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
        if show:
            plt.show()


def main():
    features_df = pd.read_parquet("./features.parquet")
    study = AblationStudy(features_df, metric="f1")
    results = study.run()
    print(results.to_string(index=False))
    results.to_csv("ablation_results.csv", index=False)
    study.plot(save_path="ablation_results.png")


if __name__ == "__main__":
    main()
