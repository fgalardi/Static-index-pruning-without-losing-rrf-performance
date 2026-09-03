import pyterrier as pt
import pyterrier_alpha as pta
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from routing.feature_router import FeatureRouter
from routing.neural_routing import NeuralRouter
from routing.prompt_based_router import PromptBasedRouter
from routing.oracle_router import OracleRouter
from routing.confidence_router import ConfidenceRouter
from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.bm25_retriever import BM25Retriever
from data.feature_groups import LABEL2ID, NON_FEATURE_COLUMNS, encode_labels
import random
from scipy.stats import shapiro, ttest_rel, wilcoxon
from sklearn.metrics import f1_score, accuracy_score
import time

# Same cutoff used by data/label_generator.py to build the labels
# (top-10 + nDCG@10), so evaluation matches the conditions the ground
# truth was defined under.
NUM_RESULTS = 10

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
                 neuralrouter=None, featurerouter=None):
        """
        :param bm25/biencoder: retrievers for the collection under
            evaluation. Default to the MS MARCO indexes; the zero-shot BEIR
            driver passes per-collection ones.
        :param neuralrouter/featurerouter: which trained variant to
            evaluate, e.g. NeuralRouter(head="mlp", target="soft"). The
            defaults must match an artifact that actually exists in
            artifacts/. Note the routers themselves are never re-fitted
            here: they load models trained on MS MARCO and are applied
            unchanged, which is what makes the BEIR runs zero-shot.
        """
        self.biencoder = biencoder or BiEncoderRetriever()
        self.bm25 = bm25 or BM25Retriever()

        self.neuralrouter = neuralrouter or NeuralRouter()

        self.featurerouter = featurerouter or FeatureRouter()

        # Cheap to construct: the 32B model is only loaded on first use
        # (see PromptBasedRouter.llm).
        self.promptrouter = PromptBasedRouter()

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
            eval_metrics=["ndcg_cut_10", "recip_rank", "map_cut_10"],
            names=names,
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

    def _predict_routes(self, queries_df, router):
        """Router predictions as 0/1 ints, whichever router is asked for."""
        if router == "neural":
            return [LABEL2ID[l] for l in self.neuralrouter.route_batch(queries_df["query"].tolist())]
        if router == "prompt":
            # route_batch() always returns one of "semantic"/"bm25", so this
            # lookup can't KeyError.
            return [LABEL2ID[l] for l in self.promptrouter.route_batch(queries_df["query"].tolist())]
        if router == "confidence":
            return [LABEL2ID[l] for l in self.confidencerouter.route_batch(queries_df)]
        return self.featurerouter.classifier().predict(self._router_features(queries_df))

    def classification_metrics(self, test_queries_df, router):
        # label_generator.py writes labels as strings; the routers produce
        # 0/1, so encode the ground truth to match.
        y_true = encode_labels(test_queries_df["label"])
        y_pred = self._predict_routes(test_queries_df, router)
        return f1_score(y_true, y_pred), accuracy_score(y_true, y_pred)

    def time(self, queries_df, router):
        start_time = time.time()
        self._predict_routes(queries_df, router)
        end_time = time.time()
        return (end_time - start_time)/len(queries_df)
