"""
Exhaustive feature-group ablation for the query router.

Every non-empty subset of FEATURE_GROUPS is trained and scored -- 2^k - 1
configurations, 63 for the six groups defined today -- instead of the six
leave-one-group-out configurations this file used to run.

Why the scoring changed together with the search
------------------------------------------------
63 configurations on one held-out split is a selection machine. The maximum
over N noisy evaluations sits about SE*sqrt(2 ln N) above the mean, and
sqrt(2 ln 63) = 2.88: on a single 518-query split the best subset would look
roughly 0.07 better than the average one with nothing real separating them.
That is the same trap the threshold sweep fell into (dev +0.0129, test
-0.0001) and the same one the hyper-parameter grid was rewritten to avoid.

So every subset is scored by repeated stratified k-fold on the SAME folds --
which makes the comparison paired -- and the output is a distribution, not a
winner: the spread between subsets next to the spread between repeats of one
subset. If the two are the same size, the choice of feature groups produces
no effect, and that is the result.

What all-subsets buys over leave-one-out
----------------------------------------
A group's effect is estimated from all 32 subsets that contain it against
the 31 that do not, instead of from a single comparison. Leave-one-out
measures a group only in the presence of every other group, so a group that
is redundant there but informative on its own scores zero. The marginal
effect reported here does not have that blind spot.

    python -m evaluation.ablation --metric ndcg --labels ./labeled_queries.parquet
    python -m evaluation.ablation --metric ndcg --repeats 1     # quick pass
"""
import argparse
import itertools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import FEATURE_GROUPS, encode_labels, feature_columns
from routing.feature_router import _build_model

METRICS = ("ndcg", "f1", "accuracy")


def attach_ndcg(features_df, labels_path):
    """
    features.parquet deliberately carries no ndcg columns -- they are the
    target the label is derived from, and feature_groups.NON_FEATURE_COLUMNS
    lists them as a leakage guard. Scoring in nDCG needs them anyway, so they
    are merged in here and never reach the model: the feature matrix is built
    from FEATURE_GROUPS alone.
    """
    if {"ndcg_bm25", "ndcg_semantic"} <= set(features_df.columns):
        return features_df
    if not labels_path:
        raise ValueError(
            "--metric ndcg needs ndcg_bm25 / ndcg_semantic. They are not in the "
            "features parquet, so pass --labels ./labeled_queries.parquet")

    lab = pd.read_parquet(labels_path)
    key = "qid" if {"qid"} <= set(features_df.columns) & set(lab.columns) else "query"
    missing = {"ndcg_bm25", "ndcg_semantic", key} - set(lab.columns)
    if missing:
        raise ValueError(f"{labels_path} has no {sorted(missing)}")

    merged = features_df.merge(lab[[key, "ndcg_bm25", "ndcg_semantic"]],
                               on=key, how="inner")
    if len(merged) != len(features_df):
        # Silent row loss here would misalign every fold, so it is reported
        # rather than tolerated.
        print(f"[ablation] warning: merging on '{key}' kept {len(merged)} of "
              f"{len(features_df)} rows -- the two files disagree on which "
              f"queries they hold")
    return merged


class AblationStudy:
    """
    Trains fresh models in memory only: routing/feature_router.py's saved
    artifact is never read or written, so an ablation run cannot clobber the
    model the evaluator uses.
    """

    def __init__(self, features_df, metric="ndcg", model_type="xgboost",
                 n_splits=5, n_repeats=3, random_state=42):
        if metric not in METRICS:
            raise ValueError(f"Unknown metric {metric!r}, choose one of {METRICS}")
        self.metric_name = metric
        self.model_type = model_type
        self.random_state = random_state

        present = set(feature_columns(features_df))
        configured = {f for g in FEATURE_GROUPS.values() for f in g}
        if missing := sorted(configured - present):
            print(f"[ablation] warning: configured but absent from the dataset, "
                  f"skipped in every subset: {missing}")
        if ungrouped := sorted(present - configured):
            # Unlike the leave-one-out version, which kept these in every
            # configuration, they are dropped: a subset has to mean exactly
            # its groups or the marginal effects are not interpretable.
            print(f"[ablation] note: not part of any group, excluded entirely: "
                  f"{ungrouped}")

        self.groups = [g for g, cols in FEATURE_GROUPS.items()
                       if any(c in present for c in cols)]
        self.X = features_df[[c for g in self.groups for c in FEATURE_GROUPS[g]
                              if c in present]]
        self.y = encode_labels(features_df["label"]).reset_index(drop=True)

        if metric == "ndcg":
            self.ndcg_bm25 = features_df["ndcg_bm25"].to_numpy(float)
            self.ndcg_semantic = features_df["ndcg_semantic"].to_numpy(float)

        # Materialised once: every subset is then evaluated on identical
        # folds, which is what makes the comparison paired and the between /
        # within split meaningful.
        cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                     random_state=random_state)
        self.folds = list(cv.split(self.X, self.y))
        self.subsets = [s for r in range(1, len(self.groups) + 1)
                        for s in itertools.combinations(self.groups, r)]

    def _score(self, y_true, y_pred, idx):
        if self.metric_name == "ndcg":
            # Each query scores the nDCG@10 of the system the router chose
            # for it; the fold's figure is the plain mean over its queries.
            # No retrieval is re-run: both values are already in the parquet,
            # one column per system.
            chosen = np.where(y_pred == 0, self.ndcg_bm25[idx],
                              self.ndcg_semantic[idx])
            return float(chosen.mean())
        if self.metric_name == "f1":
            # Macro, not the scikit-learn default: binary f1_score reports
            # the positive class alone, which here is "semantic" -- the
            # majority class, whose score barely moves when the router
            # changes.
            return float(f1_score(y_true, y_pred, average="macro"))
        return float(accuracy_score(y_true, y_pred))

    def _cv_scores(self, X):
        out = []
        for train_idx, test_idx in self.folds:
            model = _build_model(self.model_type, random_state=self.random_state)
            model.fit(X.iloc[train_idx], self.y.iloc[train_idx])
            pred = np.asarray(model.predict(X.iloc[test_idx]))
            out.append(self._score(self.y.iloc[test_idx].to_numpy(), pred, test_idx))
        return np.array(out)

    def run(self, verbose=True):
        if verbose:
            print(f"[ablation] {len(self.subsets)} subsets x {len(self.folds)} "
                  f"fits = {len(self.subsets) * len(self.folds)} models")

        self.scores_ = {}
        rows = []
        for i, subset in enumerate(self.subsets, 1):
            cols = [c for g in subset for c in FEATURE_GROUPS[g] if c in self.X.columns]
            scores = self._cv_scores(self.X[cols])
            self.scores_[subset] = scores
            rows.append({"groups": "+".join(subset), "n_groups": len(subset),
                         "n_features": len(cols), "score": float(scores.mean()),
                         "sd": float(scores.std(ddof=1))})
            if verbose:
                print(f"  [{i:3d}/{len(self.subsets)}] {scores.mean():.4f} "
                      f"+-{scores.std(ddof=1):.4f}  {'+'.join(subset)}", flush=True)

        self.results_ = (pd.DataFrame(rows)
                         .sort_values("score", ascending=False)
                         .reset_index(drop=True))
        return self.results_

    def group_effects(self):
        """
        Each group's marginal effect: the mean score of every subset that
        contains it minus the mean of every subset that does not. Averaged
        over 2^(k-1) subsets on each side, so a group is measured with and
        without every possible set of companions -- not only against the full
        model, the way leave-one-out measures it.
        """
        rows = []
        for g in self.groups:
            with_g = [s.mean() for sub, s in self.scores_.items() if g in sub]
            without = [s.mean() for sub, s in self.scores_.items() if g not in sub]
            rows.append({"group": g, "n_with": len(with_g),
                         "with": float(np.mean(with_g)),
                         "without": float(np.mean(without)),
                         "effect": float(np.mean(with_g) - np.mean(without))})
        return (pd.DataFrame(rows).sort_values("effect", ascending=False)
                .reset_index(drop=True))

    def summary(self, baseline=None):
        """min/max/mean/sd between subsets against the mean sd within one."""
        between = self.results_.score
        within = self.results_.sd.mean()
        print("\n" + "=" * 78)
        print("DISTRIBUZIONE -- il risultato e' questo, non la riga in cima")
        print("=" * 78)
        print(f"  sottoinsiemi          {len(between)}")
        print(f"  {self.metric_name:<20s} da {between.min():.4f} a {between.max():.4f}"
              f"   media {between.mean():.4f}")
        print(f"  sd fra sottoinsiemi   {between.std():.4f}")
        print(f"  sd fra fold, media    {within:.4f}")
        if baseline is not None:
            beat = int((between > baseline).sum())
            print(f"\n  sempre denso          {baseline:.4f}")
            print(f"  sottoinsiemi sopra    {beat} su {len(between)}")
        print("\n  Se le due deviazioni sono simili, la scelta dei gruppi non "
              "produce\n  un effetto distinguibile dal rumore di riaddestramento.")

    def plot(self, save_path=None):
        if not hasattr(self, "results_"):
            raise RuntimeError("run() prima di plot()")
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        within = self.results_.sd.mean()

        # 1. Does adding groups help at all? A flat cloud says no.
        ax = axes[0]
        ax.scatter(self.results_.n_groups, self.results_.score, s=18,
                   alpha=0.55, color="#4c72b0")
        by_size = self.results_.groupby("n_groups").score.mean()
        ax.plot(by_size.index, by_size.values, color="#c44e52", marker="o", lw=1.6)
        ax.set_xlabel("gruppi inclusi")
        ax.set_ylabel(self.metric_name)
        ax.set_title("punteggio per numero di gruppi")
        ax.grid(alpha=0.25)

        # 2. Marginal effect of each group over all subsets. The band is the
        #    within-subset noise: bars inside it are indistinguishable from 0.
        ax = axes[1]
        eff = self.group_effects().sort_values("effect")
        ax.barh(eff.group, eff.effect,
                color=["#55a868" if e >= 0 else "#c44e52" for e in eff.effect])
        ax.axvspan(-within, within, color="grey", alpha=0.18, zorder=0)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel(f"effetto marginale su {self.metric_name}")
        ax.set_title("contributo del gruppo (banda = rumore)")

        # 3. Between-subset spread against the within-subset spread.
        ax = axes[2]
        ax.hist(self.results_.score, bins=18, color="#4c72b0", alpha=0.8)
        m = self.results_.score.mean()
        ax.axvline(m, color="black", lw=1.2, label=f"media {m:.4f}")
        ax.axvspan(m - within, m + within, color="grey", alpha=0.22,
                   label=f"+-1 sd fra fold ({within:.4f})")
        ax.set_xlabel(self.metric_name)
        ax.set_ylabel("sottoinsiemi")
        ax.set_title("dispersione fra sottoinsiemi vs rumore")
        ax.legend(fontsize=8)

        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
            print(f"figura in {save_path}")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="./features.parquet")
    parser.add_argument("--labels", default="./labeled_queries.parquet",
                        help="parquet carrying ndcg_bm25 / ndcg_semantic, merged in "
                             "for --metric ndcg (the features file has neither)")
    parser.add_argument("--metric", default="ndcg", choices=METRICS)
    parser.add_argument("--model", default="xgboost")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3,
                        help="repetitions of the k-fold; 1 for a quick pass")
    parser.add_argument("--out", default="./results/ablation_subsets.csv")
    parser.add_argument("--plot", default="./artifacts/plots/ablation_subsets.png")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    features_df = pd.read_parquet(args.features)
    if args.metric == "ndcg":
        features_df = attach_ndcg(features_df, args.labels)
    print(f"[ablation] {len(features_df)} query da {args.features}")

    study = AblationStudy(features_df, metric=args.metric, model_type=args.model,
                          n_splits=args.folds, n_repeats=args.repeats)
    results = study.run()

    print("\n" + "=" * 78)
    print("MIGLIORI 15 SOTTOINSIEMI")
    print("=" * 78)
    print(results.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n" + "=" * 78)
    print("EFFETTO MARGINALE DI OGNI GRUPPO (su tutti i sottoinsiemi)")
    print("=" * 78)
    print(study.group_effects().to_string(index=False,
                                          float_format=lambda v: f"{v:.4f}"))

    baseline = (float(features_df["ndcg_semantic"].mean())
                if args.metric == "ndcg" else None)
    study.summary(baseline=baseline)

    from pathlib import Path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")
    if not args.no_plot:
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        study.plot(save_path=args.plot)


if __name__ == "__main__":
    main()
