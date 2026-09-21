import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyterrier as pt
import pyterrier_alpha as pta
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from routing.feature_router import MODEL_TYPES, FeatureRouter
from routing.heads import LOSSES, REG_LOSSES, SELECT_ON
from routing.neural_routing import EMBEDDERS, HEADS, NeuralRouter
from routing.neural_routing_full import FineTunedRouter
from routing.neural_routing_reg import GapRouter
from routing.nsga_routing import NsgaRouter
from routing.prompt_based_router import PromptBasedRouter
from routing.oracle_router import OracleRouter
from routing.confidence_router import ConfidenceRouter
from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.bm25_retriever import BM25Retriever
from data.dataset_loader import load_msmarco_qrels, load_nfcorpus_split
from data.feature_groups import LABEL2ID, NON_FEATURE_COLUMNS, encode_labels
from data.label_generator import MSMARCO_DIR
import random
from scipy.stats import shapiro, ttest_rel, wilcoxon
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import time

# Same cutoff used by data/label_generator.py to build the labels
# (top-10 + nDCG@10), so evaluation matches the conditions the ground
# truth was defined under.
NUM_RESULTS = 100

# Candidate-pool depth retrieved by each arm *before* RRF merges them; the
# fused list is then cut back to NUM_RESULTS. Kept equal to NUM_RESULTS for
# now to avoid extra bi-encoder cost, but note that fusing two top-10 lists
# gives RRF very little to work with (the two lists barely overlap at that
# depth). Raising this to 100/1000 is the single change that would most
# improve the fusion baseline.
FUSION_POOL_SIZE = 100

# Standard RRF constant from Cormack et al. (SIGIR'09).
RRF_K = 60


class evaluator:
    def __init__(self, router=None, bm25=None, biencoder=None,
                 neuralrouter=None, featurerouter=None, promptrouter=None,
                 finetunedrouter=None, gaprouter=None, nsgarouter=None):
        """
        :param bm25/biencoder: retrievers for the collection under
            evaluation. Default to the MS MARCO indexes; the zero-shot BEIR
            driver passes per-collection ones.
        :param neuralrouter/featurerouter: which trained variant to
            evaluate, e.g. NeuralRouter(head="mlp"). The
            defaults must match an artifact that actually exists in
            artifacts/. Note the routers themselves are never re-fitted
            here: they load models trained on MS MARCO and are applied
            unchanged, which is what makes the BEIR runs zero-shot.
        :param finetunedrouter: the end-to-end fine-tuned DistilBERT router
            (routing/neural_routing_full.py). Same contract as the others --
            trained elsewhere, loaded and applied unchanged -- but its
            artifact is a torch checkpoint rather than a joblib estimator,
            which is the only reason it needs its own parameter.
        :param gaprouter: the gap-REGRESSION router
            (routing/neural_routing_reg.py). Same encoder as the fine-tuned
            classifier; it predicts ndcg_bm25 - ndcg_semantic and diverts
            when that exceeds its threshold, rather than thresholding a
            class probability at 0.5. Its decision threshold travels in the
            checkpoint, so the system evaluated here is the one that was
            tuned, not an argmax.
        :param nsgarouter: the linear router on frozen MiniLM whose weights
            were searched by NSGA-II on macro F1 and nDCG@10 directly
            (routing/nsga_routing.py). Its intercept is its threshold, set by
            the search, so -- like the gap router -- what is evaluated here is
            the operating point that was chosen, not an argmax.
        """
        self.biencoder = biencoder or BiEncoderRetriever()
        self.bm25 = bm25 or BM25Retriever()

        self.neuralrouter = neuralrouter or NeuralRouter()

        # Cheap to construct: the checkpoint is only read on first use, the
        # same way PromptBasedRouter defers loading its LLM.
        self.finetunedrouter = finetunedrouter or FineTunedRouter()

        # Same deal: constructing it is cheap, the checkpoint is read on
        # first use.
        self.gaprouter = gaprouter or GapRouter()

        # Same again: the joblib artifact is read on first use.
        self.nsgarouter = nsgarouter or NsgaRouter()

        self.featurerouter = featurerouter or FeatureRouter()

        # Cheap to construct: the LLM is only loaded on first use
        # (see PromptBasedRouter.llm).
        self.promptrouter = promptrouter or PromptBasedRouter()

        # Not a real router: reads the ground-truth label to give the
        # upper bound of routing. See OracleRouter's docstring.
        self.oracle = OracleRouter()

        # Post-retrieval, training-free: probes both retrievers and compares
        # their Clarity. Effectiveness-oriented, not an efficiency win.
        self.confidencerouter = ConfidenceRouter(bm25=self.bm25, biencoder=self.biencoder)

        self.bm25_retriever = self.bm25.retriever(NUM_RESULTS)
        self.biencoder_retriever = self.biencoder.retriever(NUM_RESULTS)

        # Built once, outside the lambda: rebuilding a retriever per query
        # would be extremely slow over a large query set.
        self.random_retriever = pt.apply.by_query(
            lambda df: self.bm25_retriever(df) if random.random() < 0.5 else self.biencoder_retriever(df)
        )
        self.neuralrouter_retriever = self.neuralrouter.transformer() >> (
            self.bm25.transformer(NUM_RESULTS) + self.biencoder.transformer(NUM_RESULTS))
        # Structurally identical to neural_router: only the routing decision
        # differs, so any difference in the ranking metrics is attributable
        # to the router alone.
        self.finetunedrouter_retriever = self.finetunedrouter.transformer() >> (
            self.bm25.transformer(NUM_RESULTS) + self.biencoder.transformer(NUM_RESULTS))
        # Identical branches again: neural_router, finetuned_router and
        # gap_router differ only in how the `route` column is produced, so
        # the three are directly comparable and the target formulation is
        # the only thing under test.
        self.gaprouter_retriever = self.gaprouter.transformer() >> (
            self.bm25.transformer(NUM_RESULTS) + self.biencoder.transformer(NUM_RESULTS))
        # And the same branches once more, so nsga_router differs from the
        # three above only in how its weights were obtained.
        self.nsgarouter_retriever = self.nsgarouter.transformer() >> (
            self.bm25.transformer(NUM_RESULTS) + self.biencoder.transformer(NUM_RESULTS))
        self.featurerouter_retriever = self.featurerouter.transformer() >> (
            self.bm25.transformer(NUM_RESULTS) + self.biencoder.transformer(NUM_RESULTS))
        self.promptrouter_retriever = self.promptrouter.transformer() >> (
            self.bm25.transformer(NUM_RESULTS) + self.biencoder.transformer(NUM_RESULTS))
        self.confidencerouter_retriever = self.confidencerouter.transformer() >> (
            self.bm25.transformer(NUM_RESULTS) + self.biencoder.transformer(NUM_RESULTS))
        # Structurally identical to the routers above: same branches, only
        # the quality of the `route` assignment differs.
        self.oracle_retriever = self.oracle.transformer() >> (
            self.bm25.transformer(NUM_RESULTS) + self.biencoder.transformer(NUM_RESULTS))
        # Reciprocal Rank Fusion instead of a raw score sum: BM25 scores are
        # unbounded while the bi-encoder's are bounded similarities, so
        # `bm25 + biencoder` was dominated by BM25 and effectively measured
        # BM25 alone. RRF only uses ranks, so the score scales are irrelevant.
        self.rrf_retriever = pta.fusion.RRFusion(
            self.bm25.retriever(FUSION_POOL_SIZE),
            self.biencoder.retriever(FUSION_POOL_SIZE),
            k=RRF_K,
            num_results=NUM_RESULTS)

    def _router_features(self, queries_df):
        """Feature matrix for the XGBoost router: everything except the
        id/text/target columns (tolerant to any of them being absent)."""
        return queries_df.drop(columns=[c for c in NON_FEATURE_COLUMNS if c in queries_df.columns])

    def systems(self):
        """name -> transformer, for every system this evaluator can compare."""
        return {
            "random": self.random_retriever,
            "neural_router": self.neuralrouter_retriever,
            "finetuned_router": self.finetunedrouter_retriever,
            "gap_router": self.gaprouter_retriever,
            "nsga_router": self.nsgarouter_retriever,
            "feature_router": self.featurerouter_retriever,
            "prompt_router": self.promptrouter_retriever,
            "confidence_router": self.confidencerouter_retriever,
            "oracle": self.oracle_retriever,
            "bm25": self.bm25_retriever,
            "biencoder": self.biencoder_retriever,
            "rrf": self.rrf_retriever,
        }

    def evaluate_rankings(self, queries_df, qrels_df, save_dir="./runs", metrics_path=None,
                          only=None):
        """
        :param only: names of the systems to run (see systems()). Defaults to
            all of them -- which includes prompt_router, i.e. loading a 32B
            model, so pass an explicit subset when that isn't wanted.
        :param save_dir: directory where PyTerrier writes one TREC-format run
            file per system (named after `names`). save_mode="overwrite"
            means every system is re-run and its run file replaced.
            It was "reuse" -- load an existing run from disk instead of
            re-running retrieval -- which saved the bi-encoder's time but
            does not know that a system changed: evaluating four DistilBERT
            checkpoints in a row silently replayed the first one's rankings
            for all four, so nDCG/MRR/MAP came out identical to the fourth
            decimal while the confusion matrices (computed live, not from
            the run files) moved. The wasted retrieval is worth not having
            that failure mode, since it looks like a result rather than an
            error.
            Pass save_dir=None to disable saving entirely.
        :param metrics_path: optional CSV path for the per-query metrics.
            Run files contain rankings, not metrics -- this is where the
            actual per-query measure values get persisted.
        """
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        available = self.systems()
        names = list(only) if only else list(available)
        unknown = [n for n in names if n not in available]
        if unknown:
            raise ValueError(f"Unknown system(s) {unknown}; available: {list(available)}")

        results = pt.Experiment(
            [available[n] for n in names],
            queries_df, qrels_df,
            # recip_rank takes no cutoff in trec_eval; since every run here
            # is NUM_RESULTS deep, recip_rank over the run is MRR@NUM_RESULTS.
            # Same reasoning for map: a @100 cutoff on a 10-document run
            # would just be map@10 under a misleading name.
            eval_metrics=["ndcg_cut_10", "recip_rank", "map_cut_100"],
            names=names,
            perquery=True,
            save_dir=save_dir,
            save_mode="overwrite",
            save_format="trec")
        # perquery=True returns long format (qid, name, measure, value), so
        # the metric names are values of the 'measure' column, not columns.
        # 'measure' first keeps pivot[metric][retriever] indexing working.
        pivot = results.pivot(index="qid", columns=["measure", "name"], values="value")

        if metrics_path:
            pivot.to_csv(metrics_path)
        return pivot

    def statistical_test(self, pivot, metric, retriever1, retriever2, alpha=0.05):
        """
        Paired test on the per-query values: the same queries scored by both
        systems, so a paired test is the right family. Normality of the
        DIFFERENCES decides between the t-test and Wilcoxon.

        :return: (test_name, statistic, p_value, mean_difference)
        """
        a = pivot[metric][retriever1]
        b = pivot[metric][retriever2]
        diff = (a - b).dropna()

        # Two degenerate cases both tests choke on.
        if len(diff) < 3 or (diff == 0).all():
            return ("none", float("nan"), 1.0, float(diff.mean()) if len(diff) else 0.0)

        _, p_normal = shapiro(diff)
        if p_normal > alpha:
            stat, p = ttest_rel(a, b)
            name = "t-test"
        else:
            stat, p = wilcoxon(a, b)
            name = "wilcoxon"
        return (name, float(stat), float(p), float(diff.mean()))

    def _predict_routes(self, queries_df, router):
        """Router predictions as 0/1 ints, whichever router is asked for."""
        if router == "neural":
            return [LABEL2ID[l] for l in self.neuralrouter.route_batch(queries_df["query"].tolist())]
        if router == "finetuned":
            return [LABEL2ID[l] for l in self.finetunedrouter.route_batch(queries_df["query"].tolist())]
        if router == "gap":
            return [LABEL2ID[l] for l in self.gaprouter.route_batch(queries_df["query"].tolist())]
        if router == "nsga":
            return [LABEL2ID[l] for l in self.nsgarouter.route_batch(queries_df["query"].tolist())]
        if router == "prompt":
            # route_batch() always returns one of "semantic"/"bm25", so this
            # lookup can't KeyError.
            return [LABEL2ID[l] for l in self.promptrouter.route_batch(queries_df["query"].tolist())]
        if router == "confidence":
            return [LABEL2ID[l] for l in self.confidencerouter.route_batch(queries_df)]
        return self.featurerouter.predict_from_features(self._router_features(queries_df))

    def route_scores(self, queries_df, router):
        """
        P(semantic) per query, as a 1-d array: the continuous score behind
        the routing decision, which is what ROC and precision-recall need.

        Not every router has one. The prompt router emits a label from an
        LLM and the confidence router thresholds a retrieval statistic, so
        they are reported by their confusion matrix alone.

        NOTE for the gap router: its scores are a fixed monotone squashing
        of the predicted gap, not calibrated probabilities. Rankings --
        and therefore ROC and PR, which only read the ordering -- are
        valid; the absolute values are not, and a 0.5 cut on them is NOT
        that router's decision rule (it has its own threshold). That is
        why the confusion matrix here comes from _predict_routes and never
        from these scores.
        """
        if router == "neural":
            return np.asarray(self.neuralrouter.predict_proba(queries_df["query"].tolist()))
        if router == "finetuned":
            return self.finetunedrouter.predict_proba(queries_df["query"].tolist())[:, 1]
        if router == "gap":
            return self.gaprouter.predict_proba(queries_df["query"].tolist())[:, 1]
        if router == "nsga":
            # Already 1-d P(semantic). A genuine logistic of the decision
            # score, so ROC and PR read a meaningful ordering -- but NSGA-II
            # optimised decisions, not a likelihood, so the values themselves
            # are uncalibrated.
            return np.asarray(self.nsgarouter.predict_proba(queries_df["query"].tolist()))
        if router == "feature":
            return np.asarray(self.featurerouter.proba_from_features(
                self._router_features(queries_df)))
        raise NotImplementedError(
            f"router {router!r} produces decisions but no score, so ROC and "
            f"precision-recall are undefined for it")

    def classification_metrics(self, test_queries_df, router):
        """:return: (macro-F1, F1 of the semantic class, accuracy, confusion
        matrix). The matrix rows are the true class and the columns the
        predicted one, both ordered bm25 (0) then semantic (1) -- stated
        explicitly rather than inferred from the data, so a router that
        never predicts one of the two classes still produces a 2x2."""
        # label_generator.py writes labels as strings; the routers produce
        # 0/1, so encode the ground truth to match.
        y_true = encode_labels(test_queries_df["label"])
        y_pred = self._predict_routes(test_queries_df, router)
        return (f1_score(y_true, y_pred, average="macro"),
                f1_score(y_true, y_pred),
                accuracy_score(y_true, y_pred),
                confusion_matrix(y_true, y_pred, labels=[LABEL2ID["bm25"],
                                                         LABEL2ID["semantic"]]))

    def time(self, queries_df, router, warmup=True):
        """Seconds per query for the routing decision alone (no retrieval),
        except for the confidence router, whose decision *is* a retrieval."""
        if warmup:
            # First call pays model loading; measuring it would report
            # startup cost rather than throughput.
            self._predict_routes(queries_df.head(min(8, len(queries_df))), router)
        start_time = time.time()
        self._predict_routes(queries_df, router)
        end_time = time.time()
        return (end_time - start_time) / len(queries_df)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

# Evaluation sets. dl19 + dl20 are the two TREC Deep Learning tracks built
# on MS MARCO passage v1: same corpus, same NIST deep-pooled graded
# judgements. There is no dl21+ here -- TREC DL moved to MS MARCO v2 from
# 2021, a collection this index doesn't cover.
EVAL_SETS = {
    # NFCorpus test: the set the thesis reports on now. The topics come from
    # the FEATURES parquet, not the labelled one, because feature_router
    # needs its columns -- so ./features_test.parquet must exist, i.e.
    # feature_extractor must have been run on labeled_queries_test.parquet.
    #
    # Note those topics went through the epsilon filter in label_generator,
    # so this evaluates on the queries that survived the near-tie band, not
    # on all 323 test queries.
    "nfcorpus": ("./features_test.parquet",
                 lambda: load_nfcorpus_split("test").qrels),
    "dl19": ("./features_dl19.parquet",
             lambda: load_msmarco_qrels(MSMARCO_DIR / "2019qrels-pass.txt", sep=r"\s+")),
    "dl20": ("./features_dl20.parquet",
             lambda: pt.get_dataset("irds:msmarco-passage/trec-dl-2020").get_qrels()),
}

# The confidence and prompt routers are opt-in: the first re-runs both
# retrievers plus two Clarity computations per query, the second loads an
# LLM. Neither is wanted on every run.
DEFAULT_SYSTEMS = ["bm25", "biencoder", "rrf", "random", "neural_router",
                   "finetuned_router", "gap_router", "nsga_router",
                   "feature_router", "oracle"]

# router name in _predict_routes -> system name in the ranking table
ROUTERS = {"neural": "neural_router", "finetuned": "finetuned_router",
           "gap": "gap_router", "nsga": "nsga_router", "feature": "feature_router",
           "confidence": "confidence_router", "prompt": "prompt_router"}


def plot_test_diagnostics(y_true, p_semantic, matrix, path, title=""):
    """
    The reference router's decision quality on the EVALUATION set: ROC,
    precision-recall and the confusion matrix, in one figure.

    There is no loss curve here -- nothing is being trained -- and unlike
    the training figure there is a single split, because that is the whole
    point: these are the numbers that were not used to pick anything.

    :param matrix: the 2x2 from classification_metrics, i.e. the router's
        REAL decisions. Deliberately not recomputed from p_semantic at 0.5:
        the gap router decides on its own threshold, and a 0.5 cut would
        draw a matrix for a router that does not exist.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (average_precision_score, precision_recall_curve,
                                 roc_auc_score, roc_curve)
    from routing.heads import _confusion_panel

    y_true = np.asarray(y_true)
    p = np.asarray(p_semantic)
    # bm25 as the positive class for PR: diverting a query to BM25 is the
    # action the router takes, and PR -- unlike ROC -- is not symmetric.
    y0, s0 = (y_true == 0).astype(int), 1.0 - p

    fig, ax = plt.subplots(2, 2, figsize=(11, 9))

    fpr, tpr, _ = roc_curve(y_true, p)
    auc = roc_auc_score(y_true, p)
    ax[0, 0].plot(fpr, tpr, color="tab:green", label=f"AUC {auc:.3f}")
    ax[0, 0].plot([0, 1], [0, 1], ls=":", c="grey", lw=1, label="caso")
    ax[0, 0].set_xlabel("FPR")
    ax[0, 0].set_ylabel("TPR")
    ax[0, 0].set_title("ROC (positivo = semantic)", fontsize=10)
    ax[0, 0].legend(fontsize=8)

    prec, rec, _ = precision_recall_curve(y0, s0)
    ap = average_precision_score(y0, s0)
    ax[0, 1].plot(rec, prec, color="tab:green", label=f"AP {ap:.3f}")
    ax[0, 1].axhline(y0.mean(), ls=":", lw=1, c="grey",
                     label=f"tasso base {y0.mean():.3f}")
    ax[0, 1].set_xlabel("recall bm25")
    ax[0, 1].set_ylabel("precision bm25")
    ax[0, 1].set_title("precision-recall (positivo = bm25)", fontsize=10)
    ax[0, 1].legend(fontsize=8)

    (tn, fp), (fn, tp) = matrix
    pred = np.concatenate([np.zeros(tn), np.ones(fp), np.zeros(fn), np.ones(tp)])
    truth = np.concatenate([np.zeros(tn + fp), np.ones(fn + tp)])
    _confusion_panel(ax[1, 0], truth, pred, "decisioni reali")

    ax[1, 1].axis("off")
    diverted, n = tn + fn, tn + fp + fn + tp
    lines = [title, "",
             f"n = {n}   bm25 reali = {y0.mean():.3f}",
             f"accuracy   {(tn + tp) / n:.3f}",
             f"ROC AUC    {auc:.3f}",
             f"AP bm25    {ap:.3f}", "",
             f"dirottate su bm25: {diverted} di {n} ({diverted / n:.1%})"]
    if diverted:
        lines.append(f"   di cui giuste: {tn}  (precision {tn / diverted:.3f})")
    lines += ["", "AUC 0.50 = caso.", "AP sotto il tasso base = peggio del caso."]
    ax[1, 1].text(0, 1, "\n".join(lines), va="top", ha="left", fontsize=10,
                  family="monospace", transform=ax[1, 1].transAxes)

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"\nwrote {path}")


def loss_label(head):
    """What the training loss of a head was, for the y axis."""
    loss = getattr(head, "loss", None)
    return {"mse": "MSE", "huber": "Huber", "weighted": "cross-entropy pesata",
            "bce": "cross-entropy"}.get(loss, "loss")


def checkpoint_step(history):
    """The optimiser step at which the shipped weights were taken: the end of
    the epoch in `best_x`. None if the history cannot place it."""
    x, ends = list(history.get("x", [])), list(history.get("epoch_end_step", []))
    best_x = history.get("best_x")
    if best_x in x and len(ends) == len(x):
        return ends[x.index(best_x)]
    return None


def summarize_history(history):
    """
    Text lines describing the per-step training loss of a head.

    The loss at each optimiser step is the minibatch loss the gradient came
    from: measured with dropout active, on a different minibatch every time,
    while the weights move. It is therefore noisy step to step, and it is NOT
    comparable to a validation loss measured on frozen weights -- it is what
    the optimiser saw, which is what was asked for.
    """
    steps = np.asarray(history["step_loss"], dtype=float)
    ends = list(history.get("epoch_end_step", []))
    lines = [f"  {len(steps)} aggiornamenti dei pesi"
             + (f" in {len(ends)} epoche ({ends[0]} per epoca)" if ends else "")]
    # Means over whole epochs: a single minibatch is too noisy to quote.
    if ends:
        first = steps[:ends[0]].mean()
        last = steps[ends[-2] if len(ends) > 1 else 0:ends[-1]].mean()
        lines.append(f"  loss media sulla prima epoca {first:.5f}, sull'ultima {last:.5f}")
    ck = checkpoint_step(history)
    if ck is not None:
        i = ends.index(ck)
        lo = ends[i - 1] if i > 0 else 0
        lines.append(f"  pesi spediti presi al passo {ck} (fine epoca {history['best_x']}), "
                     f"loss di train media in quell'epoca {steps[lo:ck].mean():.5f}")
    va = np.asarray(history.get("val_loss", []), dtype=float)
    if len(va) and not np.all(np.isnan(va)):
        x = list(history["x"])
        j = x.index(history["best_x"]) if history.get("best_x") in x else len(x) - 1
        lines.append(f"  loss di eval: al checkpoint {va[j]:.5f}, all'ultima epoca "
                     f"{va[-1]:.5f} ({va[-1] - va[j]:+.5f} dopo il checkpoint)")
    return lines


def plot_loss_history(history, path, title="", y_label="loss"):
    """
    Two curves on one axis of optimiser steps: the training loss at every
    weight update, and the eval loss measured at the end of each epoch --
    each eval point is drawn at the step where its epoch ended, so the two
    line up in time. The vertical line is the step whose weights were
    shipped, i.e. the minimum of the eval curve.

    The two are NOT measured the same way, and the legend says so: the train
    loss is the minibatch loss with dropout on and weights moving, the eval
    loss is the whole eval fold with dropout off and weights frozen. Their
    trends are comparable; a gap between their levels is partly just that.

    A separate figure from plot_test_diagnostics on purpose: that one shows
    only the evaluation set, and this is training data.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = np.asarray(history["step_loss"], dtype=float)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(np.arange(1, len(steps) + 1), steps, color="tab:blue", lw=0.8,
            alpha=0.7, label="train: loss del batch a ogni aggiornamento")
    va = np.asarray(history.get("val_loss", []), dtype=float)
    ends = list(history.get("epoch_end_step", []))
    if len(va) == len(ends) and len(va) and not np.all(np.isnan(va)):
        ax.plot(ends, va, color="tab:orange", lw=1.8, marker="o", markersize=2.5,
                label="eval: loss a fine epoca (pesi fermi, senza dropout)")
    ck = checkpoint_step(history)
    if ck is not None:
        ax.axvline(ck, ls="--", c="grey", lw=1,
                   label=f"pesi spediti (passo {ck}, epoca {history['best_x']})")
    ax.set_xlabel("aggiornamento dei pesi (passo dell'ottimizzatore)")
    ax.set_ylabel(y_label)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"wrote {path}")


def load_eval_sets(names):
    topics = pd.concat([pd.read_parquet(EVAL_SETS[n][0]) for n in names], ignore_index=True)
    qrels = pd.concat([EVAL_SETS[n][1]() for n in names], ignore_index=True)
    # Pooling only works if the query ids are disjoint, otherwise
    # pt.Experiment would mix judgements between the sets.
    if topics["qid"].duplicated().any():
        raise ValueError("duplicate qids across the selected evaluation sets")
    return topics, qrels


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate every routing configuration: ranking metrics, "
                    "significance tests, routing accuracy and latency.")
    parser.add_argument("--sets", nargs="+", default=["nfcorpus"], choices=list(EVAL_SETS),
                        help="evaluation set(s); several are pooled")
    parser.add_argument("--reference", default="feature_router",
                        help="system compared against all the others")
    parser.add_argument("--with-prompt-router", action="store_true",
                        help="also evaluate the LLM router (loads an LLM through vllm)")
    parser.add_argument("--with-confidence-router", action="store_true",
                        help="also evaluate the post-retrieval router (probes BOTH "
                             "retrievers per query, so it is by far the slowest)")
    parser.add_argument("--prompt-model", default="./Qwen3-32B-AWQ",
                        help="LLM for the prompt router. The task is a short binary "
                             "classification, so a 8-14B AWQ build fits one 24GB card "
                             "comfortably and is plenty")
    parser.add_argument("--prompt-tp", type=int, default=2,
                        help="tensor_parallel_size, i.e. how many GPUs the LLM spans")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--diagnostics-plot", default=None,
                        help="where to write the ROC / precision-recall / confusion "
                             "matrix figure for the --reference system on the "
                             "evaluation set (default: ./diagnostics_<sets>_<reference>.png)")
    parser.add_argument("--no-diagnostics-plot", action="store_true",
                        help="skip that figure")
    # These must name variants that were actually trained: the artifact file
    # is keyed by the combination.
    parser.add_argument("--neural-encoder", default="minilm", choices=list(EMBEDDERS))
    parser.add_argument("--neural-head", default="logreg", choices=HEADS)
    parser.add_argument("--neural-select-on", default="loss", choices=SELECT_ON,
                        help="which trained variant of the mlp head to load: the "
                             "artifact name carries the selection criterion too, so "
                             "a head kept on macro F1 and one kept on the loss are "
                             "two different files")
    parser.add_argument("--neural-loss", default="bce", choices=LOSSES + REG_LOSSES,
                        help="which trained variant of the head to load: the "
                             "artifact name carries the loss, so 'weighted' and "
                             "'bce' are two different files. The regression "
                             "objectives 'mse' / 'huber' go with --neural-head "
                             "mlp-reg, whose threshold is read off the artifact "
                             "like every other head's")
    parser.add_argument("--finetuned-checkpoint", default=None,
                        help="checkpoint for the end-to-end fine-tuned router "
                             "(default: artifacts/finetuned/router_distilbert_e2e.pt). "
                             "If the file is missing the system is skipped instead "
                             "of failing halfway through the experiment")
    parser.add_argument("--gap-checkpoint", default=None,
                        help="checkpoint for the gap-regression router "
                             "(default: artifacts/finetuned/router_gap_reg.pt). "
                             "Skipped like the one above if the file is missing")
    parser.add_argument("--gap-threshold", type=float, default=None,
                        help="override the decision threshold stored in the gap "
                             "checkpoint: divert to BM25 when the predicted "
                             "ndcg_bm25 - ndcg_semantic exceeds it. Tune it on a "
                             "split you do not report on, never on these topics")
    parser.add_argument("--nsga-pca", type=int, default=16,
                        help="which nsga_router artifact to load: the number of PCA "
                             "components it was searched on (0 = raw embeddings). "
                             "Part of the artifact name, like --neural-loss")
    parser.add_argument("--nsga-select", default="ndcg", choices=("ndcg", "f1", "knee"),
                        help="which point of the NSGA-II front the loaded artifact "
                             "was taken from; also part of its name")
    parser.add_argument("--nsga-artifact", default=None,
                        help="explicit path to an nsga_router artifact, overriding "
                             "the name built from the two flags above")
    parser.add_argument("--feature-model", default="xgboost", choices=MODEL_TYPES)
    args = parser.parse_args()

    tag = "_".join(args.sets)
    topics, qrels = load_eval_sets(args.sets)
    print(f"{tag}: {len(topics)} topics, {len(qrels)} judgements\n")

    systems = list(DEFAULT_SYSTEMS)
    routers = ["neural", "finetuned", "gap", "nsga", "feature"]
    if args.with_confidence_router:
        systems.append("confidence_router")
        routers.append("confidence")
    if args.with_prompt_router:
        systems.append("prompt_router")
        routers.append("prompt")

    # Checked up front rather than lazily: the checkpoint is only read on
    # first use, so a missing one would otherwise surface inside
    # pt.Experiment, after the slow retrieval systems have already run.
    finetunedrouter = FineTunedRouter(checkpoint=args.finetuned_checkpoint)
    if not finetunedrouter.checkpoint.exists():
        print(f"skipping finetuned_router: no checkpoint at "
              f"{finetunedrouter.checkpoint}\n")
        systems.remove("finetuned_router")
        routers.remove("finetuned")

    gaprouter = GapRouter(checkpoint=args.gap_checkpoint, threshold=args.gap_threshold)
    if not gaprouter.checkpoint.exists():
        print(f"skipping gap_router: no checkpoint at {gaprouter.checkpoint}\n")
        systems.remove("gap_router")
        routers.remove("gap")
    else:
        # Printed because it is the single number that defines this system's
        # operating point, and unlike argmax it is not implicit.
        print(f"gap_router decision threshold: {gaprouter.threshold:+.4f}\n")

    # The joblib-backed routers get the same up-front existence check as the
    # torch ones. The runs are now saved with save_mode="overwrite", so a
    # missing artifact can no longer be papered over by a run file replayed
    # from an earlier evaluation -- but it would still surface as a crash
    # halfway through, after the slow retrieval systems had run. Checking here
    # turns that into a one-line skip.
    neuralrouter = NeuralRouter(encoder=args.neural_encoder, head=args.neural_head,
                                head_params={"loss": args.neural_loss,
                                             "select_on": args.neural_select_on})
    if not Path(neuralrouter.model_dir).exists():
        print(f"skipping neural_router: no artifact at {neuralrouter.model_dir}\n")
        systems.remove("neural_router")
        routers.remove("neural")

    nsgarouter = NsgaRouter(encoder=args.neural_encoder, model_dir=args.nsga_artifact,
                            n_components=args.nsga_pca, select=args.nsga_select)
    if not Path(nsgarouter.model_dir).exists():
        print(f"skipping nsga_router: no artifact at {nsgarouter.model_dir}\n")
        systems.remove("nsga_router")
        routers.remove("nsga")

    featurerouter = FeatureRouter(args.feature_model)
    if not Path(featurerouter.model_path).exists():
        print(f"skipping feature_router: no artifact at {featurerouter.model_path}\n")
        systems.remove("feature_router")
        routers.remove("feature")

    # The reference must be a system that is actually going to run. Checked
    # here, after the skips above and BEFORE retrieval: a reference whose
    # artifact is missing would otherwise surface as a KeyError in the
    # significance section, after every retrieval system had already run.
    if args.reference not in systems:
        raise SystemExit(
            f"--reference {args.reference} is not among the systems that will run "
            f"({', '.join(systems)}). If it was skipped above, its artifact is "
            f"missing; train it or point the matching flag at the right file")

    ev = evaluator(
        # head_params only steers which artifact file is loaded here; nothing
        # is trained in the evaluator.
        neuralrouter=neuralrouter,
        finetunedrouter=finetunedrouter,
        gaprouter=gaprouter,
        nsgarouter=nsgarouter,
        featurerouter=featurerouter,
        promptrouter=PromptBasedRouter(model_path=args.prompt_model,
                                       tensor_parallel_size=args.prompt_tp))

    # Run files are per set combination: reusing dl19's runs for a pooled
    # dl19+dl20 evaluation would silently drop half the topics.
    pivot = ev.evaluate_rankings(topics, qrels,
                                 save_dir=f"./runs/{tag}",
                                 metrics_path=f"./results_{tag}_per_query.csv",
                                 only=systems)
    # A system that returns nothing for a query scores 0 there, not NaN --
    # otherwise the paired tests would silently drop those queries.
    pivot = pivot.fillna(0.0)
    metrics = list(dict.fromkeys(pivot.columns.get_level_values("measure")))

    # ---- 1. ranking effectiveness -------------------------------------
    print("=" * 70)
    print("RANKING EFFECTIVENESS")
    means = pivot.mean()
    for metric in metrics:
        print(f"\n--- {metric} ---")
        print(means[metric].sort_values(ascending=False).to_string())

    # ---- 2. significance vs the reference system ----------------------
    # The oracle is excluded on purpose: it reads the ground truth, so it is
    # an upper bound rather than a competing method, and testing against it
    # answers a question that is settled by construction.
    #
    # The p-values are NOT multiplicity-corrected: each comparison is read
    # on its own, as the pairwise question it is. Note that this stops being
    # sound the moment the conclusion drawn is "the reference beat at least
    # one of these baselines" -- picking the best of several comparisons is
    # what inflates the error rate, and that framing would need a correction.
    others = [s for s in systems if s not in (args.reference, "oracle")]
    print("\n" + "=" * 70)
    print(f"SIGNIFICANCE: {args.reference} vs the others "
          f"(uncorrected, alpha={args.alpha})")
    for metric in metrics:
        rows = [(o,) + ev.statistical_test(pivot, metric, args.reference, o, args.alpha)
                for o in others]
        print(f"\n--- {metric} ---")
        print(f"{'vs':<20}{'delta':>10}{'test':>10}{'p':>12}   sig")
        for other, test, _stat, p, delta in rows:
            print(f"{other:<20}{delta:>+10.4f}{test:>10}{p:>12.4g}   "
                  f"{'*' if p < args.alpha else ''}")

    # ---- 3. distance from the oracle ----------------------------------
    # Descriptive, not a test: how much was on the table, and how much of it
    # each router actually took.
    if "oracle" in systems:
        print("\n" + "=" * 70)
        print("HEADROOM (oracle is an upper bound, not a competitor)")
        for metric in metrics:
            m = means[metric]
            best_single = m[["bm25", "biencoder"]].max()
            headroom = m["oracle"] - best_single
            print(f"\n--- {metric} ---  best single system {best_single:.4f}, "
                  f"oracle {m['oracle']:.4f}, headroom {headroom:+.4f}")
            if headroom > 0:
                # The absolute figure first: every number here is measured by
                # running that system over the same queries, so a router's
                # nDCG stands on its own and the delta is only a comparison
                # between two measured values.
                print(f"  {'system':<20}{metric:>14}{'vs best':>10}{'of headroom':>14}")
                for s in systems:
                    if s == "oracle":
                        continue
                    print(f"  {s:<20}{m[s]:>14.4f}{m[s] - best_single:>+10.4f}"
                          f"{(m[s] - best_single) / headroom:>13.1%}")

    # ---- 4. routing accuracy and latency ------------------------------
    print("\n" + "=" * 70)
    print("ROUTING DECISION: accuracy and latency, on the same queries")
    print(f"{'router':<14}{'macro-F1':>10}{'F1(sem)':>10}{'accuracy':>10}{'ms/query':>12}")
    matrices = {}
    for r in routers:
        try:
            macro_f1, f1, acc, matrix = ev.classification_metrics(topics, r)
            matrices[r] = matrix
            ms = ev.time(topics, r) * 1000
            print(f"{ROUTERS[r]:<14}{macro_f1:>10.3f}{f1:>10.3f}{acc:>10.3f}{ms:>12.3f}")
        except Exception as e:
            print(f"{ROUTERS[r]:<14}  failed: {e}")

    # The confusion matrices say what the summary metrics hide: how many
    # queries each router actually diverts to BM25, and how many of those
    # were right. A router that leaves almost everything to the dense
    # retriever scores well on accuracy and F1(sem) while deciding almost
    # nothing, and only the matrix makes that visible.
    for r, matrix in matrices.items():
        (tn, fp), (fn, tp) = matrix
        print(f"\n{ROUTERS[r]} — confusion matrix")
        print(f"{'':<18}{'pred bm25':>12}{'pred semantic':>15}{'total':>9}")
        print(f"{'true bm25':<18}{tn:>12}{fp:>15}{tn + fp:>9}")
        print(f"{'true semantic':<18}{fn:>12}{tp:>15}{fn + tp:>9}")
        print(f"{'total':<18}{tn + fn:>12}{fp + tp:>15}{tn + fp + fn + tp:>9}")
        diverted = tn + fn
        print(f"{'':<18}diverted to bm25: {diverted} of {tn + fp + fn + tp}"
              + (f", {tn} correct (precision {tn / diverted:.3f})" if diverted else ""))

    # ---- 5. diagnostics figure for the reference system ----------------
    # Only the reference, and only on the evaluation set: these are the
    # numbers nothing was selected on, unlike the panels the training
    # script draws on its dev split.
    if not args.no_diagnostics_plot:
        by_system = {v: k for k, v in ROUTERS.items()}
        ref_router = by_system.get(args.reference)
        if ref_router is None:
            print(f"\nno diagnostics figure: --reference {args.reference} is a "
                  f"retrieval system, not a router, so it makes no routing decision")
        elif "label" not in topics.columns:
            print("\nno diagnostics figure: the evaluation topics carry no `label` "
                  "column, so there is no ground truth to score the decisions against")
        else:
            try:
                _, _, _, matrix = ev.classification_metrics(topics, ref_router)
                plot_test_diagnostics(
                    encode_labels(topics["label"]),
                    ev.route_scores(topics, ref_router),
                    matrix,
                    args.diagnostics_plot or f"./diagnostics_{tag}_{args.reference}.png",
                    title=f"{args.reference} su {tag} (evaluation set)")
            except NotImplementedError as e:
                print(f"\nno diagnostics figure: {e}")
            except Exception as e:
                # A failed plot must not lose the results printed above.
                print(f"\ndiagnostics figure failed: {type(e).__name__}: {e}")

    # ---- 6. training history of the reference -----------------------------
    # The neural router's artifact carries the loss curve of the model that
    # ships (history_ survives the pickle), so it can be shown here without
    # retraining. Under --protocol cv that is the winning configuration's
    # median-loss fold, and its "validazione" is that fold's eval part.
    if args.reference == "neural_router" and "neural_router" in systems:
        head = ev.neuralrouter.classifier()
        history = getattr(head, "history_", None)
        print("\n" + "=" * 70)
        print(f"TRAINING HISTORY: neural_router ({Path(ev.neuralrouter.model_dir).name})")
        if not history or not history.get("x"):
            print("  questo artifact non contiene una storia della loss "
                  "(la sonda logreg non ne ha)")
        elif not history.get("step_loss"):
            print("  questo artifact e' stato addestrato prima che la loss venisse "
                  "registrata a ogni aggiornamento dei pesi: riaddestralo "
                  "(--stage grid) per avere la curva")
        else:
            lines = summarize_history(history)
            print(f"  loss: {loss_label(head)}")
            print("\n".join(lines))
            title = f"loss del modello valutato -- {Path(ev.neuralrouter.model_dir).name}"
            # The cv run records which fold shipped; say so when it did.
            best_json = (Path("./artifacts/grids")
                         / f"{Path(ev.neuralrouter.model_dir).stem}_best.json")
            if best_json.exists():
                import json
                rec = json.loads(best_json.read_text(encoding="utf-8"))
                losses = ", ".join(f"{v:.5f}" for v in rec.get("fold_losses", []))
                print(f"  selezione cv: fold {rec.get('fold')}, il mediano di [{losses}]")
                title += f"\nfold {rec.get('fold')} (mediano di {len(rec.get('fold_losses', []))})"
            if not args.no_diagnostics_plot:
                try:
                    plot_loss_history(history, f"./loss_{tag}_{args.reference}.png",
                                      title=title, y_label=loss_label(head))
                except Exception as e:
                    print(f"loss figure failed: {type(e).__name__}: {e}")

    means.rename("value").reset_index().to_csv(f"./results_{tag}_summary.csv", index=False)
    print(f"\nwrote ./results_{tag}_summary.csv and ./results_{tag}_per_query.csv")


if __name__ == "__main__":
    main()
