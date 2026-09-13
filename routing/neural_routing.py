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
from routing.heads import LOSSES, SELECT_ON, TorchMLPHead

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

HEADS = ("logreg", "mlp")

# Generated artifacts live under a single directory so one .gitignore line
# ("artifacts/") covers all of them. Relative to the project root, like the
# rest of the project's paths.
HEADS_DIR = Path("./artifacts/heads")
EMBEDDINGS_DIR = Path("./artifacts/embeddings")
PLOTS_DIR = Path("./artifacts/plots")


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
        return TorchMLPHead(**self.head_params)

    def train(self, train_df, cache_path=None, eval_df=None):
        """
        Fits the head and saves it. Deliberately reports nothing beyond the
        per-epoch validation line: the two routers were previously scored on
        different sets here (this one on dev, the feature router on a
        held-out slice of the training pool), which made their numbers look
        comparable when they were not. All evaluation goes through
        evaluation/evaluator.py, where every system is measured on the same
        queries.

        :param eval_df: labelled queries used for early stopping instead of
            a slice of the training data. Its embeddings are deliberately
            NOT cached: the training cache is keyed on the encoder alone and
            has already gone stale twice after the training set changed, and
            a validation set is small enough that re-encoding it costs
            nothing.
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
        if eval_df is not None:
            if not isinstance(head, TorchMLPHead):
                print("head='logreg' has no early stopping; the eval set is ignored")
            else:
                fit_kwargs["eval_set"] = (self.embed(eval_df["query"]),
                                          encode_labels(eval_df["label"]).to_numpy())
                if {"ndcg_bm25", "ndcg_semantic"} <= set(eval_df.columns):
                    # Both columns, so each validation query can be scored with
                    # whichever system the router picked for it.
                    fit_kwargs["eval_ndcg"] = ndcg_pair(eval_df)
                else:
                    print("the eval set has no ndcg_bm25 / ndcg_semantic columns, "
                          "so the router's nDCG cannot be reported")

        self.head = head.fit(X, y, **fit_kwargs)
        Path(self.model_dir).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.head, self.model_dir)
        print(f"head saved to {self.model_dir}")
        return self.head

    def classifier(self):
        if self.head is None:
            self.head = joblib.load(self.model_dir)
        return self.head

    def predict_proba(self, queries):
        """P(semantic). Useful for the ensemble / confidence-gated variants."""
        return self.classifier().predict_proba(self.embed(queries))[:, 1]

    def route_batch(self, queries):
        return [ID2LABEL[int(p)] for p in self.classifier().predict(self.embed(queries))]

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
                        help="classification head on top of the embeddings")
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
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--head-batch-size", type=int, default=1024,
                        help="examples per gradient step. On a small training set the "
                             "default leaves only a handful of updates per epoch")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=256)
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

    if args.head != "mlp" and args.loss != "bce":
        parser.error("--loss only applies to --head mlp; the linear probe is "
                     "fitted by scikit-learn and has no weighting hook here")

    head_params = dict(epochs=args.epochs, batch_size=args.head_batch_size, lr=args.lr,
                       hidden_dim=args.hidden_dim, dropout=args.dropout,
                       patience=args.patience, val_fraction=args.val_fraction,
                       select_on=args.select_on, loss=args.loss)
    router = NeuralRouter(encoder=args.encoder, head=args.head,
                          head_params=head_params if args.head == "mlp" else None)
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
    router.train(train_df, cache_path=cache, eval_df=eval_df)


if __name__ == "__main__":
    main()
