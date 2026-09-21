import argparse
import hashlib
import itertools
import json
import math
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyterrier as pt
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import ID2LABEL, encode_labels
# Defined in its own module so pickle records it as routing.heads.TorchMLPHead
# instead of __main__.TorchMLPHead, which only this script could reload.
from routing.heads import (LOSSES, REG_LOSSES, SELECT_ON, TorchMLPHead,
                           TorchMLPRegressor, TorchRBFHead, macro_f1,
                           plot_diagnostics, router_ndcg)

# Two training protocols, kept explicit rather than folded into one flag.
# They differ in WHICH MODEL ENDS UP IN THE ARTIFACT, which is not something a
# number of folds should decide silently:
#
#   holdout -- one stratified slice of the training set is held out, the head
#              watches its loss there, and the checkpoint with the lowest one
#              IS the model that ships. The shipped model saw 90% of the data
#              and its epoch count was chosen on data it never trained on.
#
#   cv      -- a grid over k stratified folds. Every configuration is
#              trained once per fold, for the same number of epochs with no
#              early stopping, and each fold's model is kept at the checkpoint
#              where ITS eval loss was lowest. The configuration with the
#              lowest mean of those k minima wins, and of its k models the one
#              whose loss is the MEDIAN ships -- no refit. The shipped model
#              saw (k-1)/k of the training set and was trained exactly as it
#              was during the search, so what was measured is what ships.
#
#              Median, not minimum: the k losses are measured on k DIFFERENT
#              eval folds, so the lowest one rewards the fold whose queries
#              happened to be easiest as much as the model. The median is the
#              configuration's typical model, and carries neither that luck
#              nor the other extreme's.
#
# Both end the same way: the threshold is tuned on --dev, which neither
# protocol touches before that point.
PROTOCOLS = ("holdout", "cv")

# The cv protocol in stages, so the expensive one is not repeated to redo a
# cheap one. The grid trains, selects and SAVES the shipped model with the
# untuned operating point; the calibration reloads that artifact and only
# moves the threshold. Retuning with a different criterion costs seconds
# instead of k x |grid| trainings.
STAGES = ("all", "grid", "calibrate")

# The default search space. Deliberately small: with k folds the standard
# error of a configuration's mean is around 0.0015 in dev-nDCG terms against a
# real spread between configurations of about 0.002, so the expected selection
# bias -- the maximum of |grid| noisy estimates, which grows like
# sqrt(2 ln |grid|) -- already exceeds the signal at four configurations and
# keeps growing. A wider grid does not buy a better winner, it buys a luckier
# one. Report the distribution over the grid, not the maximum.
#
# The axes are the ones where the data gives theory something to say: ~98k
# parameters on ~2300 queries whose target is 40-45% measurement noise, so
# what matters is how hard the model is constrained. Learning rate is here as
# optimisation hygiene; batch size is not an axis at all, being mostly the
# learning rate in disguise, and the epoch count is not one either -- every
# fold keeps its own best checkpoint along a curve of fixed length.
DEFAULT_GRID = {
    "hidden_dim": [32, 128, 256],
    "dropout": [0.1, 0.4],
    "lr": [3e-4, 1e-3],
}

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
HEADS = ("logreg", "mlp", "rbf", "mlp-reg")

# Heads fitted on the GAP rather than on its sign (heads.TorchMLPRegressor).
# They take a regression objective (--loss mse|huber) and, because their
# checkpoint has to be selected on a split that is not --dev, they require
# --select-fraction.
REG_HEADS = ("mlp-reg",)

# Head kinds trained by this file's own torch loop, i.e. everything except
# the scikit-learn linear probe. These take the head hyper-parameters and
# the --loss / --select-on flags; logreg has none of them.
TORCH_HEADS = ("mlp", "rbf", "mlp-reg")

# Generated artifacts live under a single directory so one .gitignore line
# ("artifacts/") covers all of them. Relative to the project root, like the
# rest of the project's paths.
HEADS_DIR = Path("./artifacts/heads")
EMBEDDINGS_DIR = Path("./artifacts/embeddings")
PLOTS_DIR = Path("./artifacts/plots")
GRIDS_DIR = Path("./artifacts/grids")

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
# "ndcg" is the objective itself: the mean nDCG@10 of the system the router
# picked, query by query. It is the right criterion -- it is what the thesis
# reports, and maximising it over the threshold is identical to maximising
# the |gap|-weighted accuracy, since the router's nDCG is
# mean(ndcg_semantic) + mean(gap * 1[diverted]). It is also the noisiest of
# the three: f1 and accuracy are averages over every dev query, while the
# nDCG depends only on the queries that cross the threshold and weights them
# by |gap|, so a handful of wide-margin dev queries decide where the optimum
# sits. That is exactly the quantity that has failed to transfer from dev to
# test here before, which is why the printout below always reports the
# always-dense baseline and how many queries the tuned point actually
# diverts: those two numbers are what separate an operating point from a
# collapse onto the majority system.
#
# "youden" is Youden's J = TPR - FPR, the point of the ROC curve furthest from
# the diagonal. It is symmetric in the two classes -- it equals
# recall(bm25) + recall(semantic) - 1, i.e. 2 * balanced accuracy - 1 -- so
# it gives both classes the same weight whatever their prevalence. In spirit
# that is the macro F1's choice, and it should behave like it: divert many
# queries, far more than "accuracy" or "ndcg". It is the threshold usually
# meant by "chosen on the ROC curve"; the AUC itself cannot choose a
# threshold, being the area over ALL of them.
THRESHOLD_CRITERIA = ("none", "f1", "accuracy", "ndcg", "youden")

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


def youden_j(pred, y_true):
    """
    Youden's J = TPR - FPR = recall(class 0) + recall(class 1) - 1.

    Written as the sum of the two per-class recalls because that form shows
    what the usual one hides: it does not matter which class is called
    "positive", J is the same. It ranges in [-1, 1]; both degenerate policies
    (everything to one system) score exactly 0, and so does a coin.

    A class absent from y_true contributes a recall of 0 -- the same
    convention as heads.macro_f1, and never reached on a dev split of a few
    hundred routing queries, where both classes always occur.
    """
    pred, y_true = np.asarray(pred), np.asarray(y_true)
    recalls = []
    for c in (0, 1):
        n = int((y_true == c).sum())
        recalls.append(float(((pred == c) & (y_true == c)).sum()) / n if n else 0.0)
    return float(recalls[0] + recalls[1] - 1.0)


# criterion name -> (pred, y_true, ndcg) -> higher is better. All of them are
# computed on hard decisions, so all are step functions of the threshold and
# all are searched the same way. The uniform signature is what lets the
# search stay a single function: "ndcg" needs the two per-query nDCG columns
# instead of the labels, and the others ignore them. Every caller -- this
# file, neural_routing_full.py -- must pass all three arguments.
THRESHOLD_SCORERS = {
    "f1": lambda pred, y_true, ndcg: macro_f1(pred, y_true),
    "accuracy": lambda pred, y_true, ndcg: accuracy(pred, y_true),
    "ndcg": lambda pred, y_true, ndcg: router_ndcg(pred, *ndcg),
    "youden": lambda pred, y_true, ndcg: youden_j(pred, y_true),
}


def tune_threshold(p_semantic, y_true, criterion="f1", ndcg=None):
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

    One caveat specific to criterion="ndcg". The tie-breaking rule below
    keeps the widest plateau of maximisers, which for macro F1 is a real
    variance-damping device: many thresholds give exactly the same F1,
    because F1 only counts queries. The nDCG ties only when the queries
    between two adjacent grid points have gap exactly zero, so its plateaux
    are narrow and this degenerates to the plain argmax. That is the honest
    behaviour rather than a defect, but it means the threshold chosen on the
    nDCG carries the full sampling noise of the split it was tuned on, and
    should be read on test before it is believed.

    :param p_semantic: P(class 1) per query, as predict_proba returns it.
        For a regression head this is the monotone squashing of the predicted
        gap, which orders the queries identically.
    :param y_true: encoded labels, 0 = bm25, 1 = semantic.
    :param criterion: a key of THRESHOLD_SCORERS.
    :param ndcg: (ndcg_bm25, ndcg_semantic) over the same queries as
        p_semantic. Required by criterion="ndcg", ignored by the others.
    :returns: (threshold, its score, the score at 0.5)
    """
    if criterion == "ndcg" and ndcg is None:
        raise ValueError("criterion='ndcg' needs the (ndcg_bm25, ndcg_semantic) "
                         "columns of the split the threshold is tuned on")
    score_of = THRESHOLD_SCORERS[criterion]
    p = np.asarray(p_semantic, dtype=float)
    y = np.asarray(y_true)
    base = float(score_of((p >= DEFAULT_THRESHOLD).astype(int), y, ndcg))
    uniq = np.unique(p)
    if len(uniq) < 2:
        # A constant predictor: there is nothing to separate, and every
        # threshold either side of the single value gives one of the two
        # degenerate policies. Not worth reporting as a tuned threshold.
        return DEFAULT_THRESHOLD, base, base
    grid = np.concatenate(([uniq[0] - 1e-6],
                           (uniq[:-1] + uniq[1:]) / 2.0,
                           [uniq[-1] + 1e-6]))
    scores = np.array([score_of((p >= t).astype(int), y, ndcg) for t in grid])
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


def stratified_folds(labels, n_splits=5, seed=42):
    """
    k stratified folds as a list of (train indices, eval indices).

    Disjoint folds rather than k independent random slices: each query lands
    in the eval side exactly once, so the k losses together cover the whole
    training set instead of resampling a tenth of it k times. Same cost, less
    variance, and no query counted twice.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, ev) for tr, ev in skf.split(np.zeros(len(labels)), labels)]


def expand_grid(grid):
    """The cartesian product of a {name: [values]} dict, as a list of dicts."""
    keys = sorted(grid)
    return [dict(zip(keys, combo))
            for combo in itertools.product(*(grid[k] for k in keys))]


def cross_validate(fit_fold, folds, verbose=True):
    """
    Fit one model per fold and summarise each run by the MINIMUM of its
    validation loss curve and the epoch that reached it.

    :param fit_fold: (fold) -> (fitted head, its `history_` dict). The head
        comes back at its best checkpoint, which is the model that may ship.
    :returns: (DataFrame with one row per fold, per-fold loss curves, the k
        fitted heads).

    A note on what the minimum is worth. It is a minimum over ~epochs draws of
    a noisy curve, so it is biased downward, and averaging k of them does not
    remove that bias -- it preserves it. The comparison between configurations
    stays fair only if every configuration takes the same number of draws,
    which is why the grid runs with early stopping OFF and a fixed epoch
    count: otherwise it would systematically prefer whichever configuration
    happened to run longer.
    """
    rows, curves, heads = [], [], []
    for i, fold in enumerate(folds):
        head, history = fit_fold(fold)
        losses = np.asarray(history["val_loss"], dtype=float)
        best = int(np.nanargmin(losses))
        curves.append(losses)
        heads.append(head)
        rows.append({"fold": i, "best_loss": float(losses[best]),
                     "best_epoch": int(history["x"][best]),
                     "n_train": len(fold[0]), "epochs_run": len(history["x"])})
        if verbose:
            print(f"    fold {i}: best {losses[best]:.5f} @ epoch "
                  f"{history['x'][best]}", flush=True)
    return pd.DataFrame(rows), curves, heads


def grid_search(configs, fit_fold_for, folds, verbose=True):
    """
    cross_validate every configuration.

    :param fit_fold_for: (config, fold) -> (fitted head, its history).
    :returns: (DataFrame with one row per (config, fold), {config index:
        [per-fold loss curves]}, {config index: [per-fold heads]}).

    Every configuration's heads are kept until the winner is known. They are
    small -- a few hundred thousand floats each -- and keeping them is what
    lets the shipped model be the one that was actually measured, instead of
    a re-training of it that would be a different draw.
    """
    frames, curves, heads = [], {}, {}
    for j, config in enumerate(configs):
        if verbose:
            pretty = "  ".join(f"{k}={v}" for k, v in sorted(config.items()))
            print(f"  [{j + 1}/{len(configs)}] {pretty}", flush=True)
        df, folds_curves, folds_heads = cross_validate(
            lambda fold, c=config: fit_fold_for(c, fold), folds, verbose)
        for key, value in config.items():
            df[key] = value
        df["config"] = j
        frames.append(df)
        curves[j] = folds_curves
        heads[j] = folds_heads
        if verbose:
            print(f"      mean {df.best_loss.mean():.5f} "
                  f"(sd {df.best_loss.std(ddof=1):.5f})  "
                  f"median epoch {int(df.best_epoch.median())}", flush=True)
    return pd.concat(frames, ignore_index=True), curves, heads


def select_config(results, configs):
    """
    The configuration with the lowest MEAN of the per-fold minima, plus the
    per-configuration summary.

    :param configs: the list that was searched, in the order grid_search saw
        it -- the winner is returned from it verbatim, so its values keep the
        types they were written with.
    :returns: (index of the winner, its config, the per-configuration summary)

    `median_epoch` and `epoch_sd` in the summary are descriptive: no model is
    refitted, so no epoch count is carried forward. They still say something
    worth reporting -- if the k arg-minima disagree wildly the loss curve is
    flat, and where each fold stopped improving was decided by noise.
    """
    summary = (results.groupby("config")
               .agg(mean_loss=("best_loss", "mean"),
                    sd_loss=("best_loss", "std"),
                    median_epoch=("best_epoch", "median"),
                    epoch_sd=("best_epoch", "std"),
                    fold_rows=("n_train", "mean"))
               .sort_values("mean_loss"))
    best = int(summary.index[0])
    # Taken from the list that was searched, not rebuilt from the DataFrame:
    # a frame holding both ints and floats upcasts the lot, and a hidden_dim
    # that comes back as 256.0 is a TypeError inside torch.nn.Linear.
    config = dict(configs[best])
    return best, config, summary


def median_fold(results, config_index):
    """
    The fold whose best eval loss is the median among the winner's k folds.

    With an even k there is no single median; the lower of the two middle
    values is taken, i.e. the better of the two typical models. Ties are
    broken by fold index so the choice is deterministic.
    """
    rows = results[results["config"] == config_index]
    ordered = rows.sort_values(["best_loss", "fold"], kind="mergesort")
    return int(ordered["fold"].iloc[(len(ordered) - 1) // 2])


def stratified_split(labels, fraction, seed=42):
    """
    (training indices, eval indices), with the eval side keeping the label mix
    of the whole set.

    Stratified rather than a plain random slice because the split is small
    and the classes sit near 58/42: an unstratified draw of a couple of
    hundred queries moves that ratio by a few points, and the loss it then
    measures is an average over a slightly different population than the one
    being fitted -- which is the one thing this split exists to avoid.

    Why the split is taken here at all, rather than letting the head carve
    its own internal validation slice: a run that early-stops on --dev and
    then tunes its threshold on --dev has fitted two things on the same
    queries, and the second is a free parameter chosen at the maximum of a
    noisy curve. Holding a slice of the TRAINING set out for the checkpoint
    leaves --dev untouched until the threshold, which is the only way the
    tuned operating point means anything before the test set is opened.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    picked = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        # At least one query per class, so a class that is rare in the
        # training pool does not vanish from the split that selects the
        # checkpoint.
        picked.append(idx[:max(1, int(round(len(idx) * fraction)))])
    eval_idx = np.sort(np.concatenate(picked))
    keep = np.ones(len(labels), dtype=bool)
    keep[eval_idx] = False
    return np.flatnonzero(keep), eval_idx


def _fingerprint(queries):
    """SHA-1 of the query texts in order: changes if any query, or the order,
    does."""
    return hashlib.sha1("\n".join(queries).encode("utf-8")).hexdigest()


def _fingerprint_path(cache_path):
    return Path(str(cache_path) + ".sha1")


def _stale_cache_reason(emb, queries, cache_path):
    """
    Why a cached array does not belong to these queries, or None if it does.

    The row count is checked unconditionally. The fingerprint only when its
    sidecar exists: caches written before the fingerprint existed have none,
    and one produced for the right queries should still be reused rather than
    re-encoded on principle. Shared by every router that caches embeddings
    under artifacts/embeddings (this file and routing/nsga_routing.py), since
    they read and write the SAME files.
    """
    if len(emb) != len(queries):
        return f"{len(emb)} righe per {len(queries)} query"
    fp = _fingerprint_path(cache_path)
    if fp.exists() and fp.read_text(encoding="utf-8").strip() != _fingerprint(queries):
        return "stesso numero di righe ma query diverse"
    return None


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
        """
        Encode the queries, reusing `cache_path` only if it provably holds
        THESE queries.

        The cache is keyed on the encoder and the training parquet's file
        name, not on its contents, and that parquet gets regenerated in place
        (epsilon filter on and off). A stale cache used to be returned as is:
        with a different row count the run crashed later with a length
        mismatch, with the same row count every query silently got another
        one's embedding. Now the row count is always checked, the content
        through the fingerprint next to the array, and a stale cache is
        re-encoded and overwritten. Without cache_path -- which is how every
        inference call arrives -- nothing changes.
        """
        queries = [str(q) for q in queries]
        if cache_path and os.path.exists(cache_path):
            emb = np.load(cache_path)
            stale = _stale_cache_reason(emb, queries, cache_path)
            if stale is None:
                return emb
            print(f"cache degli embedding {cache_path} ignorata: {stale}; "
                  f"ricodifico e la sovrascrivo")
        texts = [self.prefix + q for q in queries]
        emb = self.embedder.encode(texts,
                                   batch_size=self.batch_size,
                                   normalize_embeddings=self.normalize,
                                   show_progress_bar=True)
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, emb)
            _fingerprint_path(cache_path).write_text(_fingerprint(queries),
                                                    encoding="utf-8")
        return emb

    def _needs_ndcg(self, head):
        """Whether this head's fit() cannot run without the two per-query nDCG
        columns: the regressor's target IS the gap, and loss='weighted'
        weights every example by it."""
        return (isinstance(head, TorchMLPRegressor)
                or getattr(head, "loss", "bce") == "weighted")

    def _new_head(self, **overrides):
        """
        A fresh head, `head_params` optionally overridden per call.

        The overrides are what makes a grid possible without the router
        knowing anything about grids: a configuration is just a dict of
        constructor arguments.
        """
        params = {**self.head_params, **overrides}
        if self.head_kind == "logreg":
            return LogisticRegression(max_iter=1000)
        if self.head_kind == "rbf":
            return TorchRBFHead(**params)
        if self.head_kind == "mlp-reg":
            return TorchMLPRegressor(**params)
        return TorchMLPHead(**params)

    # --- the four stages ---------------------------------------------------

    def prepare(self, df, cache_path=None):
        """
        (embeddings, encoded labels, (ndcg_bm25, ndcg_semantic) or None).

        The only stage that touches the encoder, so everything downstream is
        arrays and can be exercised without a GPU or a retrieval index.
        """
        X = self.embed(df["query"], cache_path)
        y = encode_labels(df["label"]).to_numpy()
        ndcg = ((df["ndcg_bm25"].to_numpy(), df["ndcg_semantic"].to_numpy())
                if {"ndcg_bm25", "ndcg_semantic"} <= set(df.columns) else None)
        return X, y, ndcg

    def _fit_head(self, X, y, ndcg=None, eval_set=None, eval_ndcg=None,
                  select=True, **overrides):
        """Fit a head WITHOUT touching self.head -- the folds of a grid must
        not clobber the artifact the router is holding."""
        head = self._new_head(**overrides)
        kwargs = {}
        if isinstance(head, TorchMLPHead):
            kwargs["select"] = select
            if eval_set is not None:
                kwargs["eval_set"] = eval_set
                if eval_ndcg is not None:
                    kwargs["eval_ndcg"] = eval_ndcg
            if self._needs_ndcg(head):
                if ndcg is None:
                    raise ValueError(
                        f"--head {self.head_kind} / --loss "
                        f"{getattr(head, 'loss', 'bce')} needs ndcg_bm25 / "
                        "ndcg_semantic in the training parquet; regenerate it "
                        "with data/label_generator.py")
                kwargs["train_ndcg"] = ndcg
        # Anything else is a scikit-learn estimator whose fit() takes X and y
        # only: passing eval_set to LogisticRegression is a TypeError, so the
        # caller's eval set is dropped here rather than three frames deeper.
        return head.fit(X, y, **kwargs)

    def fit(self, X, y, ndcg=None, eval_set=None, eval_ndcg=None,
            select=True, **overrides):
        """Fit the head the router will ship, and reset its operating point to
        the untuned one. calibrate() moves it afterwards."""
        self.head = self._fit_head(X, y, ndcg, eval_set=eval_set,
                                   eval_ndcg=eval_ndcg, select=select,
                                   **overrides)
        self._set_threshold(DEFAULT_THRESHOLD)
        return self.head

    def fit_fold(self, X, y, ndcg, fold, **overrides):
        """
        One fold of a cross-validation: fit on its training indices, validate
        on its eval indices, return (head, loss history).

        The head comes back at the checkpoint where its eval loss was lowest
        (select=True), but the run is NOT stopped early: patience is set to
        the epoch count, so every configuration of the grid traces a curve of
        the same length and takes the same number of draws of its minimum.
        With early stopping on, configurations that improve for longer get
        more draws, their minima are biased further down, and the grid ends up
        preferring whoever ran longest.
        """
        tr, ev = fold
        epochs = overrides.get("epochs", self.head_params.get("epochs", 100))
        overrides = {**overrides, "patience": epochs}
        head = self._fit_head(
            X[tr], y[tr], None if ndcg is None else tuple(a[tr] for a in ndcg),
            eval_set=(X[ev], y[ev]),
            eval_ndcg=None if ndcg is None else tuple(a[ev] for a in ndcg),
            select=True, verbose=False, plot_path=None, **overrides)
        return head, head.history_

    def calibrate(self, X_dev, y_dev, ndcg_dev=None, criterion="none"):
        """
        Move the operating point, on a split the fitted weights have never
        seen, and report enough to tell an operating point from a collapse.

        Returns the threshold, which is also written onto the head so the
        artifact carries it.
        """
        if criterion == "none":
            return self.decision_threshold()
        if criterion == "ndcg" and ndcg_dev is None:
            print("--tune-threshold ndcg needs ndcg_bm25 / ndcg_semantic in "
                  "--dev; keeping the 0.5 of argmax")
            return self.decision_threshold()

        p_dev = self.classifier().predict_proba(X_dev)[:, 1]
        thr, tuned, base = tune_threshold(p_dev, y_dev, criterion, ndcg=ndcg_dev)
        self._set_threshold(thr)
        pred = (p_dev >= thr).astype(int)
        n_bm25 = int((pred == 0).sum())
        print(f"threshold tuned on {len(y_dev)} dev queries ({criterion}): "
              f"{DEFAULT_THRESHOLD:.2f} -> {thr:.4f}   "
              f"{criterion} {base:.4f} -> {tuned:.4f}   "
              f"({n_bm25}/{len(y_dev)} dev queries sent to bm25)")
        gap_scale = getattr(self.classifier(), "gap_scale", None)
        if gap_scale is not None:
            # The number a reader of the thesis needs is the threshold in nDCG
            # units, not the squashed score it is stored as. Inverse of the
            # logistic in TorchMLPRegressor.predict_proba, guarded at the two
            # endpoints the search can return.
            if 0.0 < thr < 1.0:
                gap_thr = -gap_scale * math.log(1.0 / (1.0 - thr) - 1.0)
                print(f"  i.e. divert to bm25 when the predicted gap exceeds "
                      f"{gap_thr:+.4f} nDCG")
            else:
                print("  i.e. a degenerate threshold: no predicted gap "
                      "corresponds to it")
        if ndcg_dev is not None:
            # The numbers that say whether this is an operating point or a
            # collapse: what not routing at all would have scored, and how
            # much of the oracle's margin the router recovers.
            sem_only = float(np.mean(ndcg_dev[1]))
            bm25_only = float(np.mean(ndcg_dev[0]))
            oracle = float(np.maximum(ndcg_dev[0], ndcg_dev[1]).mean())
            routed_ndcg = router_ndcg(pred, *ndcg_dev)
            ceiling = oracle - sem_only
            share = (f"{(routed_ndcg - sem_only) / ceiling:.1%}"
                     if ceiling > 0 else "n/a")
            print(f"  dev nDCG@10: router {routed_ndcg:.4f}   "
                  f"solo denso {sem_only:.4f}   solo bm25 {bm25_only:.4f}   "
                  f"oracolo {oracle:.4f}   ({share} del soffitto)")
        # The other criteria at the same point, so the cost of the one that
        # was optimised is visible rather than inferred.
        for other in THRESHOLD_SCORERS:
            if other == criterion or (other == "ndcg" and ndcg_dev is None):
                continue
            print(f"  at that threshold: {other} "
                  f"{THRESHOLD_SCORERS[other](pred, y_dev, ndcg_dev):.4f}")
        if n_bm25 in (0, len(y_dev)):
            # The search reached an endpoint of the grid: the head never
            # separates the classes well enough for any split to beat sending
            # everything one way. Worth shouting about, because the router has
            # stopped routing.
            print("  WARNING: the tuned threshold is degenerate -- every dev "
                  "query goes to one system, so the router is not routing. "
                  "Read this as a result about the head, not as an operating "
                  "point to report")
        print("  (dev figures -- the threshold is a fitted parameter, so read "
              "it on test)")
        return thr

    def save(self):
        Path(self.model_dir).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.head, self.model_dir)
        print(f"head saved to {self.model_dir}")
        return self.model_dir

    # --- the holdout protocol, as one call ---------------------------------

    def train(self, train_df, cache_path=None, eval_df=None,
              threshold_criterion="none", select_fraction=0.0, seed=42):
        """
        The holdout protocol end to end: prepare, fit, calibrate, save.

        Kept as one entry point because every command written before the
        stages existed goes through it, and because for this protocol there is
        nothing to stage -- the whole thing is one training.

        :param eval_df: labelled queries used for the threshold search, and --
            only when select_fraction is 0 -- for early stopping too. Its
            embeddings are deliberately NOT cached: the training cache is
            keyed on the encoder alone and has already gone stale twice after
            the training set changed, and a validation set is small enough
            that re-encoding it costs nothing.
        :param select_fraction: fraction of the TRAINING set held out,
            stratified on the label, for the head to watch its loss on and
            select its checkpoint. With it, --dev is never seen during fitting
            and is used for the decision threshold alone. 0 keeps the older
            behaviour, where --dev does both. Required by the regression
            heads, which have no internal validation path.
        """
        X, y, ndcg_train = self.prepare(train_df, cache_path)
        head_probe = self._new_head()
        is_reg = isinstance(head_probe, TorchMLPRegressor)
        if self._needs_ndcg(head_probe) and ndcg_train is None:
            raise ValueError(
                f"--head {self.head_kind} / --loss "
                f"{getattr(head_probe, 'loss', 'bce')} needs ndcg_bm25 / "
                "ndcg_semantic in the training parquet; regenerate it with "
                "data/label_generator.py")

        eval_set = eval_ndcg = None
        if select_fraction > 0:
            tr_idx, ev_idx = stratified_split(y, select_fraction, seed)
            eval_set = (X[ev_idx], y[ev_idx])
            if ndcg_train is not None:
                # Both sides follow the same indices, otherwise the targets
                # and the weights would be paired with the wrong queries.
                eval_ndcg = tuple(a[ev_idx] for a in ndcg_train)
                ndcg_train = tuple(a[tr_idx] for a in ndcg_train)
            X, y = X[tr_idx], y[tr_idx]
            print(f"checkpoint selected on {len(ev_idx)} queries held out of the "
                  f"training set ({select_fraction:.0%}, stratified on the label); "
                  f"{len(tr_idx)} left to fit on")
        elif is_reg:
            raise ValueError(
                f"--head {self.head_kind} needs --select-fraction > 0: its loss has "
                "to be watched on some split, and that split must not be --dev, "
                "which the threshold is tuned on")

        X_dev = y_dev = ndcg_dev = None
        if eval_df is not None:
            X_dev, y_dev, ndcg_dev = self.prepare(eval_df)
            if select_fraction > 0:
                print("--dev is used for the decision threshold only; the "
                      "checkpoint was selected on the split held out of the "
                      "training set")
            elif not isinstance(head_probe, TorchMLPHead):
                print("head='logreg' has no early stopping; the eval set is used "
                      "only for the decision threshold")
            else:
                eval_set, eval_ndcg = (X_dev, y_dev), ndcg_dev
                if ndcg_dev is None:
                    print("the eval set has no ndcg_bm25 / ndcg_semantic columns, "
                          "so the router's nDCG cannot be reported")

        self.fit(X, y, ndcg_train, eval_set=eval_set, eval_ndcg=eval_ndcg,
                 select=True)
        if threshold_criterion != "none" and X_dev is None:
            print(f"--tune-threshold {threshold_criterion} needs --dev; "
                  "keeping the 0.5 of argmax")
        elif threshold_criterion != "none":
            self.calibrate(X_dev, y_dev, ndcg_dev, threshold_criterion)
        self.save()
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


def run_cv(router, train_df, eval_df, args, cache_path=None):
    """
    The cv protocol, in stages: grid (train, select, save) -> calibrate.

    No refit: the model that ships is the median-loss fold model of the
    winning configuration, exactly as it was trained and measured during the
    search. The grid saves it with the untuned operating point; the
    calibration reloads it and only moves the threshold, so `--stage
    calibrate` retunes in seconds instead of repeating k x |grid| trainings.
    """
    stem = Path(router.model_dir).stem
    GRIDS_DIR.mkdir(parents=True, exist_ok=True)
    grid_path = GRIDS_DIR / f"{stem}_grid.csv"
    best_path = GRIDS_DIR / f"{stem}_best.json"

    X, y, ndcg = router.prepare(train_df, cache_path)

    if args.stage in ("all", "grid"):
        grid = json.loads(args.grid) if args.grid else DEFAULT_GRID
        configs = expand_grid(grid)
        folds = stratified_folds(y, args.folds, args.seed)
        print(f"grid: {len(configs)} configurations x {args.folds} folds = "
              f"{len(configs) * args.folds} trainings, {args.epochs} epochs each, "
              f"no early stopping, each fold kept at its best checkpoint")
        results, curves, heads = grid_search(
            configs,
            lambda config, fold: router.fit_fold(X, y, ndcg, fold, **config),
            folds)
        results.to_csv(grid_path, index=False)
        best, config, summary = select_config(results, configs)
        print(f"\ngrid written to {grid_path}")
        print(summary.to_string(float_format=lambda v: f"{v:.5f}"))
        # The spread across the grid against the spread across folds: if the
        # first is the smaller of the two, the hyper-parameters move less than
        # the re-training does, and that is the result -- not the winner.
        spread = summary["mean_loss"].std(ddof=1)
        within = results.groupby("config")["best_loss"].std(ddof=1).mean()
        print(f"\nsd across configurations {spread:.5f}   "
              f"mean sd across folds {within:.5f}   "
              f"-> {'la griglia sposta meno del fold' if spread < within else 'la griglia sposta piu del fold'}")

        fold = median_fold(results, best)
        rows = results[results["config"] == best].sort_values("fold")
        print(f"\nwinner: {config}")
        for _, r in rows.iterrows():
            mark = "  <- mediana, spedito" if int(r.fold) == fold else ""
            print(f"  fold {int(r.fold)}: loss {r.best_loss:.5f} @ epoch "
                  f"{int(r.best_epoch)}{mark}")
        print(f"  epoche migliori sui fold: mediana {int(rows.best_epoch.median())}, "
              f"sd {rows.best_epoch.std(ddof=1):.1f}")

        router.head = heads[best][fold]
        router._set_threshold(DEFAULT_THRESHOLD)

        # The training figure for the model that actually ships, on its own
        # fold: the same four panels the holdout protocol draws, with "dev"
        # meaning this fold's eval side.
        plot_path = router.head_params.get("plot_path")
        if plot_path:
            tr, ev = folds[fold]
            head = router.head
            y_label = ("cross-entropy" if not isinstance(head, TorchMLPRegressor)
                       else ("MSE" if head.loss == "mse" else "Huber"))
            try:
                plot_diagnostics(
                    head.history_,
                    train=(y[tr], head.predict_proba(X[tr])[:, 1]),
                    val=(y[ev], head.predict_proba(X[ev])[:, 1]),
                    path=plot_path, y_label=y_label,
                    title=f"{head._plot_title()}  fold {fold} (mediana di {args.folds})")
            except Exception as exc:
                # A failed figure must not lose the model the grid just paid for.
                print(f"  diagnostics figure failed: {type(exc).__name__}: {exc}")

        chosen = rows[rows["fold"] == fold].iloc[0]
        record = {"config": config, "config_index": best, "fold": fold,
                  "fold_losses": [float(v) for v in rows.best_loss],
                  "fold_best_epochs": [int(v) for v in rows.best_epoch],
                  "chosen_loss": float(chosen.best_loss),
                  "chosen_best_epoch": int(chosen.best_epoch),
                  "epochs": args.epochs, "batch_size": args.head_batch_size,
                  "fold_train_rows": int(chosen.n_train),
                  "train_rows": int(len(y))}
        best_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"  selection written to {best_path}")
        router.save()

    if args.stage == "grid":
        return

    if args.stage in ("all", "calibrate"):
        if args.stage == "calibrate":
            router.classifier()          # reload the model the grid saved
        if eval_df is None:
            print("no --dev: the threshold stays at the untuned operating point")
            return
        X_dev, y_dev, ndcg_dev = router.prepare(eval_df)
        router.calibrate(X_dev, y_dev, ndcg_dev, args.tune_threshold)
        router.save()


def main():
    parser = argparse.ArgumentParser(
        description="Train the frozen-embedder query router")
    parser.add_argument("--encoder", default="minilm", choices=list(EMBEDDERS),
                        help="frozen sentence embedder (default: minilm)")
    parser.add_argument("--head", default="logreg", choices=HEADS,
                        help="head on top of the embeddings: 'logreg' a linear "
                             "probe, 'mlp' one hidden ReLU layer, 'rbf' the same "
                             "but with radial units around learned prototypes -- "
                             "local decision regions instead of half-spaces, a bias "
                             "that only pays with a FROZEN encoder like this one. "
                             "'mlp-reg' is the same MLP fitted on the GAP itself "
                             "rather than on its sign: one linear output, an MSE or "
                             "Huber objective, and a threshold on the predicted gap "
                             "instead of on a posterior. It needs --select-fraction "
                             "and the ndcg columns in both parquets")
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
                        help="labelled queries parquet the decision threshold is "
                             "tuned on -- and, under --protocol holdout with "
                             "--select-fraction 0, early-stopped on as well")
    parser.add_argument("--protocol", default="holdout", choices=PROTOCOLS,
                        help="'holdout' holds one stratified slice of the training "
                             "set out, selects the checkpoint on it and SHIPS that "
                             "model. 'cv' runs a grid over k stratified folds with "
                             "no early stopping, picks the configuration with the "
                             "lowest mean of the per-fold best eval losses, and "
                             "ships ITS MEDIAN-LOSS FOLD MODEL as trained -- no "
                             "refit. Both then tune the threshold on --dev")
    parser.add_argument("--stage", default="all", choices=STAGES,
                        help="which part of --protocol cv to run: 'grid' trains, "
                             "selects and saves the model with the untuned operating "
                             "point; 'calibrate' reloads that artifact and only "
                             "retunes the threshold on --dev. Ignored by --protocol "
                             "holdout")
    parser.add_argument("--folds", type=int, default=5,
                        help="stratified folds of the training set for --protocol cv")
    parser.add_argument("--grid", default=None,
                        help="JSON object overriding DEFAULT_GRID, e.g. "
                             "'{\"hidden_dim\": [64, 256], \"lr\": [1e-3]}'. Keys "
                             "are head constructor arguments. Keep it small: the "
                             "expected selection bias grows like sqrt(2 ln n) and "
                             "already exceeds the real spread between "
                             "configurations at four of them")
    # Head hyper-parameters. Defaults match TorchMLPHead's own, so leaving
    # them alone reproduces the previous behaviour exactly.
    parser.add_argument("--select-on", default="loss", choices=SELECT_ON,
                        help="what early stopping keeps: 'loss' the lowest validation "
                             "loss, 'ndcg' the highest mean nDCG@10 of the router on "
                             "the validation split (needs the ndcg columns), 'f1' the "
                             "highest macro F1 -- which counts queries rather than "
                             "weighting them by what the decision was worth, so it "
                             "can prefer a router with a lower nDCG. Both maximised "
                             "criteria are averaged over the last few validations to "
                             "damp the maximum-over-the-run bias. Under --protocol cv "
                             "it is the checkpoint kept in each fold; the choice of "
                             "configuration is always on the mean fold loss")
    parser.add_argument("--loss", default="bce", choices=LOSSES + REG_LOSSES,
                        help="classification heads: 'bce' treats every query alike; "
                             "'weighted' weights each one by |ndcg_bm25 - "
                             "ndcg_semantic|, the cost-sensitive form of maximising "
                             "the routing gain -- near-ties stop driving the gradient "
                             "without needing an epsilon filter. Regression heads: "
                             "'mse' squared error on the gap (the default for them), "
                             "'huber' the same with the large residuals kept from "
                             "dominating. Everything but 'bce' needs the ndcg columns "
                             "in the parquets")
    parser.add_argument("--huber-delta", type=float, default=0.15,
                        help="below this residual --loss huber is quadratic, above it "
                             "linear. Lower = more robust to the qrel outliers; "
                             "ignored by every other loss")
    parser.add_argument("--select-fraction", type=float, default=0.0,
                        help="--protocol holdout only: hold this fraction of the "
                             "TRAINING set out, stratified on the label, and select "
                             "the checkpoint on it -- which leaves --dev to the "
                             "threshold search alone, so the two fitted decisions are "
                             "made on different queries. 0 keeps the older protocol, "
                             "where --dev does both. Required by --head mlp-reg")
    parser.add_argument("--seed", type=int, default=42,
                        help="seed for the head's initialisation, for the "
                             "--select-fraction draw and for the --folds split")
    parser.add_argument("--tune-threshold", default="none", choices=THRESHOLD_CRITERIA,
                        help="how the decision threshold on P(semantic) is chosen on "
                             "--dev, instead of the 0.5 that argmax implies: 'f1' "
                             "maximises macro F1, 'accuracy' the fraction of correct "
                             "decisions, 'none' keeps 0.5. The loss stays "
                             "cross-entropy either way, which estimates the posterior; "
                             "only the operating point moves. 'accuracy' on classes "
                             "at 58/42 rewards answering with the majority, so expect "
                             "it to divert fewer queries than 'f1'. 'ndcg' maximises "
                             "the router's own mean nDCG@10 on --dev, which is the "
                             "objective itself and also the noisiest of the three "
                             "criteria -- it is decided by the few dev queries that "
                             "cross the threshold, weighted by what crossing it was "
                             "worth. 'youden' maximises TPR - FPR, the ROC point "
                             "furthest from the diagonal: both classes weighted "
                             "equally whatever their prevalence, so expect it to "
                             "divert as many queries as 'f1' does. The threshold is "
                             "saved inside the head, so the evaluator picks it up "
                             "with no flag of its own. Needs --dev")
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
                             "Loss curves, ROC and the two confusion matrices, "
                             "each on train and dev")
    parser.add_argument("--no-plot", action="store_true",
                        help="skip the diagnostics figure")
    args = parser.parse_args()

    # The flag combination is checked BEFORE anything is read from disk: an
    # impossible run should fail in milliseconds, not after a parquet load.
    if args.head in REG_HEADS:
        # "bce" is only the parser's default; for a regression head it means
        # "not specified", and the head's own default is mse.
        if args.loss == "bce":
            args.loss = "mse"
        elif args.loss not in REG_LOSSES:
            parser.error(f"--head {args.head} is a regressor on the gap and takes "
                         f"--loss {' / '.join(REG_LOSSES)}, not {args.loss!r}")
        if args.protocol == "holdout" and args.select_fraction <= 0:
            parser.error(f"--head {args.head} needs --select-fraction > 0 under "
                         "--protocol holdout: its loss has to be watched on a "
                         "split, and that split must not be --dev, which the "
                         "threshold is tuned on")
    else:
        if args.loss in REG_LOSSES:
            parser.error(f"--loss {args.loss} is a regression objective; it goes with "
                         f"--head {' / '.join(REG_HEADS)}")
        if args.head not in TORCH_HEADS and args.loss != "bce":
            parser.error(f"--loss only applies to {' / '.join(TORCH_HEADS)}; the "
                         "linear probe is fitted by scikit-learn and has no "
                         "weighting hook here")
    if not 0.0 <= args.select_fraction < 1.0:
        parser.error("--select-fraction must be in [0, 1)")
    if args.protocol == "cv":
        if args.head not in TORCH_HEADS:
            parser.error(f"--protocol cv needs a head with a training loop "
                         f"({' / '.join(TORCH_HEADS)}); the linear probe has no "
                         "loss curve to cross-validate")
        if args.folds < 2:
            parser.error("--folds must be at least 2; one fold is the holdout "
                         "protocol, and that is --protocol holdout")
        if args.select_fraction > 0:
            parser.error("--select-fraction belongs to --protocol holdout: under "
                         "cv the held-out data is the folds, and the model that "
                         "ships is the winner's median-loss fold model")
        if args.grid:
            try:
                json.loads(args.grid)
            except json.JSONDecodeError as exc:
                parser.error(f"--grid is not valid JSON: {exc}")

    train_df = pd.read_parquet(args.train)
    print(f"training on {len(train_df)} queries from {args.train}")
    eval_df = pd.read_parquet(args.dev) if args.dev else None
    if eval_df is not None:
        print(f"{len(eval_df)} dev queries from {args.dev}"
              + (" (threshold only)"
                 if args.protocol == "cv" or args.select_fraction > 0
                 else " (early stopping and threshold)"))

    head_params = dict(epochs=args.epochs, batch_size=args.head_batch_size, lr=args.lr,
                       hidden_dim=args.hidden_dim, dropout=args.dropout,
                       patience=args.patience, val_fraction=args.val_fraction,
                       select_on=args.select_on, loss=args.loss,
                       random_state=args.seed)
    if args.head == "rbf":
        head_params["n_centers"] = args.rbf_centers
    if args.head in REG_HEADS:
        head_params["huber_delta"] = args.huber_delta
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

    if args.protocol == "holdout":
        router.train(train_df, cache_path=cache, eval_df=eval_df,
                     threshold_criterion=args.tune_threshold,
                     select_fraction=args.select_fraction, seed=args.seed)
    else:
        run_cv(router, train_df, eval_df, args, cache_path=cache)


if __name__ == "__main__":
    main()
