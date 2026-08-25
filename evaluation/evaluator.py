import pyterrier as pt
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from routing.feature_router import FeatureRouter
from routing.neural_routing import NeuralRouter
from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.bm25_retriever import BM25Retriever
from data.feature_groups import NON_FEATURE_COLUMNS, encode_labels
import random
from scipy.stats import shapiro, ttest_rel, wilcoxon
from sklearn.metrics import f1_score, accuracy_score
import time

# Same cutoff used by data/label_generator.py to build the labels
# (top-10 + nDCG@10), so evaluation matches the conditions the ground
# truth was defined under.
NUM_RESULTS = 10


class evaluator:
    def __init__(self, router):
        self.biencoder = BiEncoderRetriever()
        self.bm25 = BM25Retriever()

        self.neuralrouter = NeuralRouter()

        self.featurerouter = FeatureRouter()

        self.bm25_retriever = self.bm25.retriever(NUM_RESULTS)
        self.biencoder_retriever = self.biencoder.retriever(NUM_RESULTS)

        # Built once, outside the lambda: rebuilding a retriever per query
        # would be extremely slow over a large query set.
        self.random_retriever = pt.apply.by_query(
            lambda df: self.bm25_retriever(df) if random.random() < 0.5 else self.biencoder_retriever(df)
        )
        self.neuralrouter_retriever = self.neuralrouter.transformer() >> (
            self.bm25.transformer(NUM_RESULTS) + self.biencoder.transformer(NUM_RESULTS))
        self.featurerouter_retriever = self.featurerouter.transformer() >> (
            self.bm25.transformer(NUM_RESULTS) + self.biencoder.transformer(NUM_RESULTS))
        self.lin_comb_retriever = (self.bm25_retriever + self.biencoder_retriever)

    def _router_features(self, queries_df):
        """Feature matrix for the XGBoost router: everything except the
        id/text/target columns (tolerant to any of them being absent)."""
        return queries_df.drop(columns=[c for c in NON_FEATURE_COLUMNS if c in queries_df.columns])

    def evaluate_rankings(self, queries_df, qrels_df, save_dir="./runs", metrics_path=None):
        """
        :param save_dir: directory where PyTerrier writes one TREC-format run
            file per system (named after `names`). save_mode="reuse" means an
            already-present run is loaded from disk instead of re-running
            retrieval -- a big time saver for the bi-encoder.
            WARNING: "reuse" doesn't know that a system changed. After
            retraining a router or changing NUM_RESULTS, delete the stale run
            files (or switch to save_mode="overwrite"), otherwise you'll be
            silently evaluating the previous version.
            Pass save_dir=None to disable saving entirely.
        :param metrics_path: optional CSV path for the per-query metrics.
            Run files contain rankings, not metrics -- this is where the
            actual per-query measure values get persisted.
        """
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        results = pt.Experiment(
            [self.random_retriever, self.neuralrouter_retriever, self.featurerouter_retriever,
             self.bm25_retriever, self.biencoder_retriever, self.lin_comb_retriever],
            queries_df, qrels_df,
            eval_metrics=["ndcg_cut_10", "recip_rank_cut_10", "map_cut_100"],
            names=["random", "neural_router", "feature_router", "bm25", "biencoder", "lin_comb"],
            perquery=True,
            save_dir=save_dir,
            save_mode="reuse", 
            save_format="trec")
        # perquery=True returns long format (qid, name, measure, value), so
        # the metric names are values of the 'measure' column, not columns.
        # 'measure' first keeps pivot[metric][retriever] indexing working.
        pivot = results.pivot(index="qid", columns=["measure", "name"], values="value")

        if metrics_path:
            pivot.to_csv(metrics_path)
        return pivot

    def statistical_test(self, pivot, metric, retriever1, retriever2, alpha=0.05):
        diff = pivot[metric][retriever1] - pivot[metric][retriever2]

        stat, p = shapiro(diff)

        if p > alpha:
            return ttest_rel(pivot[metric][retriever1], pivot[metric][retriever2])
        else:
            return wilcoxon(pivot[metric][retriever1], pivot[metric][retriever2])

    def classification_metrics(self, test_queries_df, router):
        # label_generator.py writes labels as strings; both routers below
        # produce 0/1, so encode the ground truth to match.
        y_true = encode_labels(test_queries_df["label"])
        if router == "neural":
            y_pred = self.neuralrouter.classifier().predict(test_queries_df["query"].tolist(), truncation=True)
            y_pred = [1 if p["label"] == "semantic" else 0 for p in y_pred]
        else:
            y_pred = self.featurerouter.classifier().predict(self._router_features(test_queries_df))
        return f1_score(y_true, y_pred), accuracy_score(y_true, y_pred)

    def time(self, queries_df, router):
        if router == "neural":
            start_time = time.time()
            self.neuralrouter.classifier().predict(queries_df["query"].tolist(), truncation=True)
            end_time = time.time()
        else:
            start_time = time.time()
            self.featurerouter.classifier().predict(self._router_features(queries_df))
            end_time = time.time()
        return (end_time - start_time)/len(queries_df)
