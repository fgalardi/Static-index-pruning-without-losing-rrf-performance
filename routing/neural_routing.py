import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyterrier as pt
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import ID2LABEL, encode_labels
# Defined in its own module so pickle records it as routing.heads.TorchMLPHead
# instead of __main__.TorchMLPHead, which only this script could reload.
from routing.heads import (LOSSES, SELECT_ON, TorchMLPHead, TorchRBFHead,
                           macro_f1)

# encoder -> (path, query prefix, whether to L2-normalise)
#
# MiniLM is a sentence-transformers checkpoint: contrastive sentence-level
# training with MEAN pooling, so its frozen embeddings are genuinely good
# sentence representations.
#
# DistilBERT is NOT a sentence-transformers checkpoint. SentenceTransformer
# still loads it, wrapping it with a default MEAN pooling layer (it prints a
# warning saying so). That is a fairer frozen baseline than the [CLS]+pooler
# path AutoModelForSequenceClassification would take, but DistilBERT was
# pretrained with masked language modelling only -- no sentence-level
# objective -- so expect MiniLM to beat it here despite being 3x smaller.
# That contrast is itself worth reporting: what matters for a frozen probe
# is how the encoder was trained, not how big it is.
EMBEDDERS = {
    "minilm": ("./all-MiniLM-L6-v2", "", False),
    "distilbert": ("./distilbert-router-base", "", False),
}

# "logreg" is the linear probe, "mlp" one hidden ReLU layer, "rbf" the same
# head with localised units around learned prototypes instead (see
# heads.TorchRBFHead). The head kind is already part of the artifact name, so
# the three never overwrite each other.
HEADS = ("logreg", "mlp", "rbf")

# Head kinds trained by this file's own torch loop, i.e. everything except
# the scikit-learn linear probe. These take the head hyper-parameters and
# the --loss / --select-on flags; logreg has none of them.
TORCH_HEADS = ("mlp", "rbf")

# Generated artifacts live under a single directory so one .gitignore line
# ("artifacts/") covers all of them. Relative to the project root, like the
# rest of the project's paths.
HEADS_DIR = Path("./artifacts/heads")
EMBEDDINGS_DIR = Path("./artifacts/embeddings")
PLOTS_DIR = Path("./artifacts/plots")

# How the decision threshold on P(semantic) is chosen once the head is
# trained. "none" keeps 0.5, which is what argmax over the two softmax
# outputs does and what every run before this flag existed did. "f1" picks
# the threshold that maximises macro F1 on --dev, "accuracy" the one that
# maximises the plain fraction of correct decisions.
#
# "accuracy" is there to be compared against "f1", not because it is a
# better target: with the classes at roughly 58/42 it scores 0.58 for
# answering "semantic" every time, so maximising it pulls the threshold
# towards the majority class -- the collapse these routers already tend
# towards. Expect it to divert fewer queries than "f1" does, and watch the
# degenerate-threshold warning train() prints.
#
# A criterion maximising the F1 of the bm25 class alone -- the point of the
# bm25 precision-recall curve touching the highest F1 iso-contour -- was
# tried and removed. It ignores the semantic class, so the degenerate
# all-bm25 policy scores 2*prev/(1 + prev) on it, about 0.59 at a bm25
# prevalence of 0.42, which a head with an AUC near 0.55 does not reliably
# beat: on a pure-noise predictor the search sent 495 dev queries out of
# 500 to bm25, raising F1(bm25) from 0.49 to 0.61 while macro F1 collapsed
# to 0.32. Optimising a criterion the thesis does not report, and that
# rewards not routing, is not an operating point worth having.
THRESHOLD_CRITERIA = ("none", "f1", "accuracy")

# The threshold of plain argmax, and the fallback whenever tuning is off or
# impossible.
DEFAULT_THRESHOLD = 0.5

# The tuned threshold is stored on the fitted head rather than on the
# router, so joblib carries it inside the same artifact: whoever reloads
# the head (evaluator.py, the ensemble and confidence routers, an analysis
# notebook) gets the decision rule the threshold belongs to, instead of a
# head whose operating point silently reverts to 0.5. The attribute is set
# from here, so heads.py stays untouched and an artifact trained before
# this existed still loads -- getattr just falls back to 0.5.
THRESHOLD_ATTR = "decision_threshold_"


def accuracy(pred, y_true):
    """Fraction of correct decisions. Written out for the same reason
    heads.macro_f1 is: this module is imported by the evaluator, which
    should not need sklearn loaded to unpickle a head."""
    return float((np.asarray(pred) == np.asarray(y_true)).mean())


# criterion name -> (pred, y_true) -> higher is better. Both are computed on
# hard decisions, so both are step functions of the threshold and both are
# searched the same way.
THRESHOLD_SCORERS = {"f1": macro_f1, "accuracy": accuracy}


def tune_threshold(p_semantic, y_true, criterion="f1"):
    """
    The threshold on P(semantic) that maximises `criterion` on a held-out
    set.

    This is the plug-in rule, and it is deliberately NOT a change of
    training objective. Cross-entropy is a proper scoring rule, so the head
    estimates P(semantic | query); for an F-measure the Bayes-optimal
    classifier is a threshold on exactly that posterior (Koyejo et al.
    2014, "Consistent Binary Classification with Generalized Performance
    Metrics"). Estimating the posterior well and then choosing the
    threshold is therefore consistent for the criterion, while optimising a
    differentiable F1 surrogate buys nothing asymptotically and destroys
    the calibration the threshold search -- and the confidence-gated
    variants -- rely on. The same holds for accuracy, whose Bayes-optimal
    rule is the threshold at 0.5 under a calibrated posterior: tuning it
    here corrects the miscalibration the head actually has.

    The grid is every midpoint between two adjacent predicted
    probabilities. As the threshold sweeps [0, 1] there are at most n + 1
    distinct prediction vectors, and they change only when it crosses a
    predicted probability, so this grid enumerates every threshold rule
    that exists: the optimum is found exactly rather than approximated on a
    linspace. The two extremes are included so the degenerate all-bm25 and
    all-semantic policies are in the search rather than excluded by
    construction: if the head has no signal, the honest answer is that one
    of them wins.

    :param p_semantic: P(class 1) per query, as predict_proba returns it.
    :param y_true: encoded labels, 0 = bm25, 1 = semantic.
    :param criterion: a key of THRESHOLD_SCORERS.
    :returns: (threshold, its score, the score at 0.5)
    """
    score_of = THRESHOLD_SCORERS[criterion]
    p = np.asarray(p_semantic, dtype=float)
    y = np.asarray(y_true)
    base = float(score_of((p >= DEFAULT_THRESHOLD).astype(int), y))
    uniq = np.unique(p)
    if len(uniq) < 2:
        # A constant predictor: there is nothing to separate, and every
        # threshold either side of the single value gives one of the two
        # degenerate policies. Not worth reporting as a tuned threshold.
        return DEFAULT_THRESHOLD, base, base
    grid = np.concatenate(([uniq[0] - 1e-6],
                           (uniq[:-1] + uniq[1:]) / 2.0,
                           [uniq[-1] + 1e-6]))
    scores = np.array([score_of((p >= t).astype(int), y) for t in grid])
    best = float(scores.max())
    # The optimum is a plateau, and there can be several of them: neither
    # criterion is unimodal in the threshold -- macro F1 averages the F1 of
    # two classes whose precision-recall curves move in opposite directions
    # as the threshold rises, and accuracy steps up and down query by query
    # -- so the tied candidates need not be contiguous and
    # their median could easily fall in a gap between two plateaux, where
    # the score is NOT the maximum. So: split the tied
    # candidates into runs of adjacent grid points, keep the widest run --
    # the flattest part of the optimum, and so the operating point least
    # likely to be an artefact of a handful of dev queries -- and take its
    # middle, which sits as far as possible from the two decision flips
    # that bound it.
    tied = np.flatnonzero(scores >= best - 1e-12)
    runs = np.split(tied, np.flatnonzero(np.diff(tied) > 1) + 1)
    widest = max(runs, key=len)
    return float(np.median(grid[widest])), best, float(base)


class NeuralRouter:
    """
    Frozen sentence embedder + trainable classification head.

    The embedder's weights are never updated: SentenceTransformer.encode()
    only runs inference, and the sole trained component is the scikit-learn
    head fitted on the resulting vectors. Because the embedder is fixed, a
    query's embedding never changes during training, so embeddings are
    computed once (and optionally cached to disk); fitting the head then
    takes seconds.

    head="logreg" is a linear probe: it answers "is the routing signal
    linearly available in this embedding?". head="mlp" adds one hidden
    layer for the non-linear case. Both are cheap enough to just run both.
    Note that the choice of head barely affects inference latency -- that is
    dominated by the embedder's forward pass.
    """

    def __init__(self, encoder="minilm", head="logreg", model_dir=None, batch_size=256,
                 head_params=None):
        """:param head_params: keyword arguments for the MLP head (epochs,
        batch_size, lr, patience, select_on, ...). Ignored by the linear
        probe, which has none of them."""
        self.encoder = encoder
        self.model_path, self.prefix, self.normalize = EMBEDDERS[encoder]
        self.head_kind = head
        self.batch_size = batch_size
        self.head_params = head_params or {}
        # One artifact per (encoder, head, loss, select_on) so the variants
        # don't overwrite each other. The defaults add no suffix, so artifacts
        # trained before those flags existed keep their names -- and a head
        # selected on F1 can no longer silently replace one selected on the
        # loss, which is the same collision the grid's CSV names had.
        self.model_dir = str(model_dir or HEADS_DIR /
                             f"routing_head_{encoder}_{head}{self.variant_suffix()}.joblib")
        self._embedder = None
        self.head = None

    def variant_suffix(self):
        """The part of the artifact name that distinguishes trained variants."""
        loss_tag = self.head_params.get("loss", "bce")
        select_tag = self.head_params.get("select_on", "loss")
        return (("" if loss_tag == "bce" else f"_{loss_tag}")
                + ("" if select_tag == "loss" else f"_{select_tag}"))

    @property
    def embedder(self):
        """Loaded lazily so constructing the router stays cheap."""
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.model_path)
        return self._embedder

    def embed(self, queries, cache_path=None):
        if cache_path and os.path.exists(cache_path):
            return np.load(cache_path)
        texts = [self.prefix + str(q) for q in queries]
        emb = self.embedder.encode(texts,
                                   batch_size=self.batch_size,
                                   normalize_embeddings=self.normalize,
                                   show_progress_bar=True)
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, emb)
        return emb

    def _new_head(self):
        if self.head_kind == "logreg":
            return LogisticRegression(max_iter=1000)
        if self.head_kind == "rbf":
            return TorchRBFHead(**self.head_params)
        return TorchMLPHead(**self.head_params)

    def train(self, train_df, cache_path=None, eval_df=None,
              threshold_criterion="none"):
        """
        Fits the head and saves it. Deliberately reports nothing beyond the
        per-epoch validation line and, when tuning is on, the threshold
        search: the two routers were previously scored on different sets
        here (this one on dev, the feature router on a held-out slice of the
        training pool), which made their numbers look comparable when they
        were not. All evaluation goes through evaluation/evaluator.py, where
        every system is measured on the same queries.

        :param eval_df: labelled queries used for early stopping, and for
            the threshold search. Its embeddings are deliberately NOT
            cached: the training cache is keyed on the encoder alone and
            has already gone stale twice after the training set changed, and
            a validation set is small enough that re-encoding it costs
            nothing.
        :param threshold_criterion: what the decision threshold is chosen on
            using eval_df -- "f1" for macro F1, "accuracy" for the plain
            fraction of correct decisions, "none" to keep the 0.5 of argmax.
            Anything but "none" needs eval_df.
        """
        X = self.embed(train_df["query"], cache_path)
        y = encode_labels(train_df["label"])

        head = self._new_head()
        fit_kwargs = {}

        def ndcg_pair(df):
            """The two per-query nDCG@10 columns, as the head expects them."""
            return (df["ndcg_bm25"].to_numpy(), df["ndcg_semantic"].to_numpy())

        # loss="weighted" weights each training example by how much the choice
        # is worth on that query, so it needs both nDCG columns. Checked here
        # rather than inside fit() so the error arrives before the queries are
        # encoded.
        if getattr(head, "loss", "bce") == "weighted":
            if not {"ndcg_bm25", "ndcg_semantic"} <= set(train_df.columns):
                raise ValueError(
                    "--loss weighted needs ndcg_bm25 / ndcg_semantic in the "
                    "training parquet; regenerate it with data/label_generator.py")
            fit_kwargs["train_ndcg"] = ndcg_pair(train_df)
        # Encoded once and reused for both early stopping and the threshold
        # search, so the dev queries are never embedded twice -- and so the
        # linear probe, which has no early stopping, still gets a tuned
        # threshold. That combination is the purest form of the plug-in
        # method: a calibrated probability estimate plus a threshold.
        X_dev = y_dev = None
        if eval_df is not None:
            X_dev = self.embed(eval_df["query"])
            y_dev = encode_labels(eval_df["label"]).to_numpy()
            if not isinstance(head, TorchMLPHead):
                print("head='logreg' has no early stopping; the eval set is used "
                      "only for the decision threshold")
            else:
                fit_kwargs["eval_set"] = (X_dev, y_dev)
                if {"ndcg_bm25", "ndcg_semantic"} <= set(eval_df.columns):
                    # Both columns, so each validation query can be scored with
                    # whichever system the router picked for it.
                    fit_kwargs["eval_ndcg"] = ndcg_pair(eval_df)
                else:
                    print("the eval set has no ndcg_bm25 / ndcg_semantic columns, "
                          "so the router's nDCG cannot be reported")

        self.head = head.fit(X, y, **fit_kwargs)
        self._set_threshold(DEFAULT_THRESHOLD)
        if threshold_criterion != "none":
            if X_dev is None:
                print(f"--tune-threshold {threshold_criterion} needs --dev; "
                      "keeping the 0.5 of argmax")
            else:
                p_dev = self.head.predict_proba(X_dev)[:, 1]
                thr, tuned, base = tune_threshold(p_dev, y_dev, threshold_criterion)
                self._set_threshold(thr)
                pred = (p_dev >= thr).astype(int)
                n_bm25 = int((pred == 0).sum())
                print(f"threshold tuned on {len(y_dev)} dev queries "
                      f"({threshold_criterion}): "
                      f"{DEFAULT_THRESHOLD:.2f} -> {thr:.4f}   "
                      f"{threshold_criterion} {base:.4f} -> {tuned:.4f}   "
                      f"({n_bm25}/{len(y_dev)} dev queries sent to bm25)")
                # The other criterion at the same point, so the cost of the
                # one that was optimised is visible rather than inferred.
                other = "accuracy" if threshold_criterion == "f1" else "f1"
                print(f"  at that threshold: {other} "
                      f"{THRESHOLD_SCORERS[other](pred, y_dev):.4f}")
                if n_bm25 in (0, len(y_dev)):
                    # The search reached an endpoint of the grid: the head
                    # never separates the classes well enough for any split
                    # to beat sending everything one way. Worth shouting
                    # about, because the router has stopped routing.
                    print("  WARNING: the tuned threshold is degenerate -- every "
                          "dev query goes to one system, so the router is not "
                          "routing. Read this as a result about the head, not "
                          "as an operating point to report")
                # Tuned on the same split that early stopping selected the
                # checkpoint on, so these numbers are optimistic by exactly
                # as much as any other dev figure. The honest reading is
                # what the evaluator reports on the test set.
                print("  (dev figures -- the threshold is a fitted parameter, "
                      "so read it on test)")
        Path(self.model_dir).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.head, self.model_dir)
        print(f"head saved to {self.model_dir}")
        return self.head

    def _set_threshold(self, value):
        setattr(self.head, THRESHOLD_ATTR, float(value))

    def decision_threshold(self):
        """
        P(semantic) at or above which a query goes to the dense retriever.

        Read off the fitted head, so a reloaded artifact keeps the operating
        point it was tuned to; 0.5 for heads trained before --tune-threshold
        existed, which is what argmax gave them.
        """
        return float(getattr(self.classifier(), THRESHOLD_ATTR, DEFAULT_THRESHOLD))

    def classifier(self):
        if self.head is None:
            self.head = joblib.load(self.model_dir)
        return self.head

    def predict_proba(self, queries):
        """P(semantic). Useful for the ensemble / confidence-gated variants."""
        return self.classifier().predict_proba(self.embed(queries))[:, 1]

    def route_batch(self, queries):
        # Thresholded rather than head.predict(), which is an argmax and so
        # is nailed to 0.5. With an untuned head the two agree on every
        # input except an exact 0.50/0.50 tie, which argmax resolves to
        # bm25 and ">=" to semantic -- that needs bitwise-equal logits, so
        # nothing changes in practice for the runs that came before.
        p = self.classifier().predict_proba(self.embed(queries))[:, 1]
        return [ID2LABEL[int(v)] for v in (p >= self.decision_threshold())]

    def transformer(self):
        return pt.apply.generic(
            lambda df: df.assign(route=self.route_batch(df["query"].tolist()))
        )


def main():
    parser = argparse.ArgumentParser(
        description="Train the frozen-embedder query router")
    parser.add_argument("--encoder", default="minilm", choices=list(EMBEDDERS),
                        help="frozen sentence embedder (default: minilm)")
    parser.add_argument("--head", default="logreg", choices=HEADS,
                        help="classification head on top of the embeddings: "
                             "'logreg' a linear probe, 'mlp' one hidden ReLU layer, "
                             "'rbf' the same but with radial units around learned "
                             "prototypes -- local decision regions instead of "
                             "half-spaces, which is a bias that only pays with a "
                             "FROZEN encoder like this one")
    # With --loss bce an exact tie is a full-weight example whose label is
    # a tie-breaking convention, so this router wants labels generated WITH
    # an epsilon filter. With --loss weighted the ties carry weight zero and
    # either file works. The gap regressor wants the opposite, hence a flag
    # rather than a hardcoded path.
    parser.add_argument("--train", default="./labeled_queries.parquet",
                        help="labelled queries parquet to fit the head on")
    parser.add_argument("--no-cache", action="store_true",
                        help="re-encode the queries instead of reusing the cached embeddings")
    parser.add_argument("--dev", default=None,
                        help="labelled queries parquet to early-stop on (e.g. a sample of "
                             "MS MARCO dev). Without it the head carves a slice out of the "
                             "training set, which inherits any skew that set has")
    # Head hyper-parameters. Defaults match TorchMLPHead's own, so leaving
    # them alone reproduces the previous behaviour exactly.
    parser.add_argument("--select-on", default="loss", choices=SELECT_ON,
                        help="what early stopping keeps: 'loss' the lowest validation "
                             "loss, 'ndcg' the highest mean nDCG@10 of the router on "
                             "--dev (needs the ndcg columns), 'f1' the highest macro "
                             "F1 -- which counts queries rather than weighting them by "
                             "what the decision was worth, so it can prefer a router "
                             "with a lower nDCG. Both maximised criteria are averaged "
                             "over the last few validations to damp the maximum-over-"
                             "the-run bias")
    parser.add_argument("--loss", default="bce", choices=LOSSES,
                        help="'bce' treats every query alike; 'weighted' weights "
                             "each one by |ndcg_bm25 - ndcg_semantic|, which is the "
                             "cost-sensitive form of maximising the routing gain -- "
                             "near-ties stop driving the gradient without needing an "
                             "epsilon filter. Needs the ndcg columns in the parquets")
    parser.add_argument("--tune-threshold", default="none", choices=THRESHOLD_CRITERIA,
                        help="how the decision threshold on P(semantic) is chosen on "
                             "--dev, instead of the 0.5 that argmax implies: 'f1' "
                             "maximises macro F1, 'accuracy' the fraction of correct "
                             "decisions, 'none' keeps 0.5. The loss stays "
                             "cross-entropy either way, which estimates the posterior; "
                             "only the operating point moves. 'accuracy' on classes "
                             "at 58/42 rewards answering with the majority, so expect "
                             "it to divert fewer queries than 'f1'. The threshold is "
                             "saved inside the head, so the evaluator picks it up with "
                             "no flag of its own. Needs --dev")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--head-batch-size", type=int, default=1024,
                        help="examples per gradient step. On a small training set the "
                             "default leaves only a handful of updates per epoch")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=256,
                        help="width of the hidden layer; ignored by --head rbf, "
                             "whose width is --rbf-centers")
    parser.add_argument("--rbf-centers", type=int, default=64,
                        help="number of radial units; ignored by --head mlp")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--val-fraction", type=float, default=0.1,
                        help="size of the internal validation slice, used only when "
                             "--dev is not given")
    parser.add_argument("--plot", default=None,
                        help="where to write the training diagnostics figure "
                             "(default: artifacts/plots/routing_head_<encoder>_<head>.png). "
                             "Loss curves, ROC, precision-recall and the confusion "
                             "matrices, each on train and validation")
    parser.add_argument("--no-plot", action="store_true",
                        help="skip the diagnostics figure")
    args = parser.parse_args()

    train_df = pd.read_parquet(args.train)
    print(f"training on {len(train_df)} queries from {args.train}")
    eval_df = pd.read_parquet(args.dev) if args.dev else None
    if eval_df is not None:
        print(f"early stopping on {len(eval_df)} queries from {args.dev}")

    if args.head not in TORCH_HEADS and args.loss != "bce":
        parser.error(f"--loss only applies to {' / '.join(TORCH_HEADS)}; the linear "
                     "probe is fitted by scikit-learn and has no weighting hook here")

    head_params = dict(epochs=args.epochs, batch_size=args.head_batch_size, lr=args.lr,
                       hidden_dim=args.hidden_dim, dropout=args.dropout,
                       patience=args.patience, val_fraction=args.val_fraction,
                       select_on=args.select_on, loss=args.loss)
    if args.head == "rbf":
        head_params["n_centers"] = args.rbf_centers
    router = NeuralRouter(encoder=args.encoder, head=args.head,
                          head_params=head_params if args.head in TORCH_HEADS else None)
    # Same suffix as the artifact, so the figure and the model that produced
    # it always travel together.
    plot_path = None if args.no_plot else (
        args.plot or str(PLOTS_DIR / f"routing_head_{args.encoder}_{args.head}"
                                     f"{router.variant_suffix()}.png"))
    router.head_params["plot_path"] = plot_path
    # Encoding is the only real cost, and the cache key depends on the
    # encoder alone: embeddings don't change when the head does, so trying
    # both heads re-encodes nothing.
    # The cache key carries the training file's name as well as the encoder.
    # Keyed on the encoder alone it would be reloaded for a different --train
    # -- embeddings of the wrong queries, in the wrong order, returned in
    # silence whenever the two files happened to have the same length.
    cache = None if args.no_cache else str(
        EMBEDDINGS_DIR / f"query_emb_{args.encoder}_{Path(args.train).stem}.npy")
    router.train(train_df, cache_path=cache, eval_df=eval_df,
                 threshold_criterion=args.tune_threshold)


if __name__ == "__main__":
    main()
