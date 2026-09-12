import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyterrier as pt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import (ID2LABEL, NON_FEATURE_COLUMNS, encode_labels,
                                 feature_columns)

MODEL_TYPES = ("xgboost", "lightgbm", "logreg")

# Same artifacts/ tree the neural router writes into, so a single
# .gitignore line covers every generated model.
MODELS_DIR = Path("./artifacts/models")

# Label permutations used to establish what a meaningless mutual information
# looks like on this data. See mutual_info_ranking.
MI_PERMUTATIONS = 30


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


def mutual_info_ranking(X, y, n_permutations=MI_PERMUTATIONS, random_state=42):
    """
    Mutual information between each feature and the label, next to what the
    SAME estimator returns when the labels are shuffled.

    The null column is the point. sklearn's mutual_info_classif is a k-NN
    estimator: it is biased upward and noisy, so on a weak signal it reports
    a comfortably positive value for a feature that carries nothing. Every
    feature here would look "informative" on its own number. Shuffling the
    labels n_permutations times measures that floor per feature, and
    z = (mi - null_mean) / null_sd says how far the real value sits above it.

    Two limits worth knowing before acting on the ranking:

    - It is UNIVARIATE. Two features carrying the same signal both rank high
      and keeping both adds nothing (query_length and avg_idf are correlated
      here); a feature useful only in combination ranks low and gets dropped.
      evaluation/ablation.py answers the joint question.
    - Computed on the whole training set. Selecting here and then measuring
      the benefit by cross-validation on the same rows lets the choice of
      features see the validation folds. The ranking is a description of this
      training set; to claim a selected subset generalises, the selection has
      to happen inside each fold.

    NaNs (clarity / nqc / prf_idf when they cannot be computed) are
    median-filled for the estimate only -- the tree models consume them
    natively and training is unaffected.
    """
    from sklearn.feature_selection import mutual_info_classif

    cols = list(X.columns)
    Xf = X.fillna(X.median(numeric_only=True)).to_numpy(dtype=float)
    y = np.asarray(y)

    mi = mutual_info_classif(Xf, y, random_state=random_state)

    rng = np.random.default_rng(random_state)
    null = np.empty((n_permutations, len(cols)))
    for i in range(n_permutations):
        null[i] = mutual_info_classif(Xf, rng.permutation(y), random_state=random_state)

    null_mean, null_sd = null.mean(axis=0), null.std(axis=0, ddof=1)
    # A feature whose null never varies (a constant, or one with very few
    # distinct values) would divide by zero; treated as carrying nothing.
    z = np.where(null_sd > 0, (mi - null_mean) / np.where(null_sd > 0, null_sd, 1), 0.0)

    return (pd.DataFrame({"feature": cols, "mi": mi, "null_mean": null_mean,
                          "null_sd": null_sd, "z": z})
            .sort_values("z", ascending=False).reset_index(drop=True))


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
        # The columns the model was fitted on, in order. Populated on load;
        # None means "every feature column", which is how artifacts written
        # before feature selection existed behave.
        self.features = None
        self._loaded = False

    def train(self, train_dataset, labels, mi=None):
        """:param mi: the mutual-information ranking, stored alongside the
        model so the artifact records why these columns were chosen."""
        self.model.fit(train_dataset, labels)
        self.features = list(train_dataset.columns)
        Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
        # A dict rather than the bare estimator: the fitted columns have to
        # travel with it, or inference silently feeds the model a different
        # feature matrix than it was trained on. classifier() still accepts
        # the old bare-estimator artifacts.
        joblib.dump({"model": self.model, "features": self.features,
                     "mi": None if mi is None else mi.to_dict("records")},
                    self.model_path)
        self._loaded = True
        return self.model

    def classifier(self):
        """Loads the model trained by main() from disk. Use this from any
        other file (evaluator.py etc.) -- no retraining needed."""
        if not self._loaded:
            obj = joblib.load(self.model_path)
            if isinstance(obj, dict) and "model" in obj:
                self.model, self.features = obj["model"], obj.get("features")
            else:
                # Artifact written before selection existed: it was fitted on
                # every feature column, in dataframe order.
                self.model, self.features = obj, None
            self._loaded = True
        return self.model

    def _align(self, X):
        """The fitted columns, in the fitted order, whatever the caller passed.

        Defensive on purpose: several entry points build their own feature
        matrix from feature_columns(df), which is the FULL set. Once a model
        is fitted on a subset, handing it the full matrix is a silent
        wrong-answer bug rather than an error.
        """
        self.classifier()
        if self.features is None or list(X.columns) == self.features:
            return X
        if missing := [c for c in self.features if c not in X.columns]:
            raise ValueError(f"{self.model_path} was fitted on columns missing "
                             f"from this dataframe: {missing}")
        return X[self.features]

    def _features(self, df):
        self.classifier()
        if self.features is not None:
            return self._align(df)
        return df.drop(columns=[c for c in NON_FEATURE_COLUMNS if c in df.columns])

    def proba_from_features(self, X):
        """P(semantic), as a 1-d array."""
        return self.classifier().predict_proba(self._align(X))[:, 1]

    def predict_from_features(self, X):
        return self.classifier().predict(self._align(X))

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
    parser.add_argument("--select-mi", type=int, default=None, metavar="K",
                        help="keep the K features with the highest mutual "
                             "information with the label and fit on those only")
    parser.add_argument("--select-mi-z", type=float, default=None, metavar="Z",
                        help="keep instead every feature whose mutual information "
                             "sits more than Z standard deviations above its "
                             "label-permutation null (2.0 is a reasonable start)")
    parser.add_argument("--mi-report", action="store_true",
                        help="print the ranking and fit on every feature anyway")
    parser.add_argument("--mi-permutations", type=int, default=MI_PERMUTATIONS,
                        help="label shuffles used to estimate the null per feature")
    args = parser.parse_args()

    if args.select_mi is not None and args.select_mi_z is not None:
        parser.error("--select-mi and --select-mi-z are two ways to pick the same "
                     "cut; use one")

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

    ranking = None
    if args.select_mi is not None or args.select_mi_z is not None or args.mi_report:
        ranking = mutual_info_ranking(X, y, n_permutations=args.mi_permutations)
        print(f"\nmutual information vs the label, against a null from "
              f"{args.mi_permutations} label shuffles")
        print("z = how many null standard deviations the real value sits above "
              "its own floor\n")
        print(ranking.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        n_real = int((ranking.z > 2).sum())
        print(f"\n{n_real} of {len(ranking)} features sit above z=2; "
              f"{int((ranking.z > 3).sum())} above z=3")

        if args.select_mi is not None:
            keep = ranking.feature.head(args.select_mi).tolist()
        elif args.select_mi_z is not None:
            keep = ranking.loc[ranking.z > args.select_mi_z, "feature"].tolist()
        else:
            keep = None

        if keep is not None:
            if not keep:
                parser.error("the cut kept no feature; lower --select-mi-z or use "
                             "--select-mi K")
            # Fitted in dataframe order rather than MI order, so the column
            # list is stable across runs and readable next to the parquet.
            keep = [c for c in X.columns if c in set(keep)]
            print(f"\nfitting on {len(keep)} of {X.shape[1]} features: {keep}")
            X = X[keep]

    router = FeatureRouter(args.model, random_state=42)
    router.train(X, y, mi=ranking)
    print(f"model saved to {router.model_path}")


if __name__ == "__main__":
    main()
