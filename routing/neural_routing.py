import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
import pyterrier as pt
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import ID2LABEL, encode_labels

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

    def __init__(self, encoder="minilm", head="logreg", model_dir=None, batch_size=256):
        self.encoder = encoder
        self.model_path, self.prefix, self.normalize = EMBEDDERS[encoder]
        self.head_kind = head
        self.batch_size = batch_size
        # One artifact per (encoder, head) so the variants don't overwrite
        # each other.
        self.model_dir = model_dir or f"./routing_head_{encoder}_{head}.joblib"
        self._embedder = None
        self.head = None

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
            np.save(cache_path, emb)
        return emb

    def _new_head(self):
        if self.head_kind == "logreg":
            # class_weight left at None to match the other routers, which
            # currently run unweighted.
            return LogisticRegression(max_iter=1000)
        return MLPClassifier(hidden_layer_sizes=(256,), max_iter=100, random_state=42)

    def train(self, train_df, eval_df=None, cache_path=None):
        X = self.embed(train_df["query"], cache_path)
        y = encode_labels(train_df["label"])

        self.head = self._new_head().fit(X, y)
        joblib.dump(self.head, self.model_dir)
        print(f"head saved to {self.model_dir}")

        if eval_df is not None:
            y_pred = self.classifier().predict(self.embed(eval_df["query"]))
            y_true = encode_labels(eval_df["label"])
            print(confusion_matrix(y_true, y_pred))
            # macro avg is the honest number on an imbalanced set: accuracy
            # stays high even if one class is never predicted.
            print(classification_report(y_true, y_pred, target_names=["bm25", "semantic"]))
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
    parser.add_argument("--no-cache", action="store_true",
                        help="re-encode the queries instead of reusing the cached embeddings")
    args = parser.parse_args()

    train_df = pd.read_parquet("./labeled_queries.parquet")
    eval_df = pd.read_parquet("./labeled_queries_dev.parquet")

    router = NeuralRouter(encoder=args.encoder, head=args.head)
    # Encoding is the only real cost, and the cache key depends on the
    # encoder alone: embeddings don't change when the head does, so trying
    # both heads re-encodes nothing.
    cache = None if args.no_cache else f"./query_emb_{args.encoder}_train.npy"
    router.train(train_df, eval_df, cache_path=cache)


if __name__ == "__main__":
    main()
