import sys
import os
import pyterrier as pt
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.bm25_retriever import BM25Retriever
from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.qpptk_index_adapter import compute_uniform_clarity

# Documents retrieved by each arm as a "probe" before deciding. Small on
# purpose: this is a confidence signal, not the final ranking.
PROBE_SIZE = 10

# Margin the dense retriever's clarity must beat BM25's by. 0.0 = plain
# argmax. NOTE: this is NOT the same scale as label_generator.py's margins
# (nDCG@10 on the pooled splits, log-rank on the training ones) -- clarity
# lives on a different scale again, so don't copy those values across.
CLARITY_EPSILON = 0.0

DEFAULT_LABEL = "bm25"


class ConfidenceRouter:
    """
    Post-retrieval router: unlike the feature/neural/prompt routers, which
    decide from the query text alone, this one actually runs both retrievers
    (shallow probe) and inspects how confident each result list looks, using
    Clarity as the confidence signal.

    Both clarity values are computed against the *lexical* Terrier index
    with a uniform-weight relevance model (see
    qpptk_index_adapter.compute_uniform_clarity), so the two numbers measure
    the same thing -- how focused the retrieved set's term distribution is
    relative to the corpus -- and are directly comparable. Higher clarity is
    the standard QPP signal for "this result list looks good".

    Training-free: needs no labels, so it can't overfit label_generator's
    labelling scheme. But it is NOT an efficiency win -- deciding requires
    running both retrievers, so it will be the slowest system in the latency
    table. It is an effectiveness-oriented method and should be reported as
    such.
    """

    def __init__(self, probe_size=PROBE_SIZE, epsilon=CLARITY_EPSILON, default_label=DEFAULT_LABEL,
                 bm25=None, biencoder=None):
        self.bm25 = bm25 or BM25Retriever()
        self.biencoder = biencoder or BiEncoderRetriever()
        self.probe_size = probe_size
        self.epsilon = epsilon
        self.default_label = default_label
        self.index_path = self.bm25.index_path
        self.bm25_probe = self.bm25.retriever(probe_size)
        self.biencoder_probe = self.biencoder.retriever(probe_size)

    def _decide(self, qid, query, bm25_res, dense_res):
        clarity_bm25 = compute_uniform_clarity(qid, query, bm25_res, self.index_path)
        clarity_dense = compute_uniform_clarity(qid, query, dense_res, self.index_path)
        # If either side has no usable signal we can't compare, so fall back
        # rather than route on a half-measured comparison.
        if clarity_bm25 is None or clarity_dense is None:
            return self.default_label
        return "semantic" if clarity_dense > clarity_bm25 + self.epsilon else "bm25"

    def route_batch(self, queries_df):
        """
        :param queries_df: dataframe with 'qid' and 'query' columns
        :return: list of "bm25"/"semantic", aligned with queries_df's rows
        """
        topics = queries_df[["qid", "query"]]
        # Two batch retrievals for the whole set, instead of two per query.
        bm25_all = self.bm25_probe(topics)
        dense_all = self.biencoder_probe(topics)
        bm25_by_qid = dict(tuple(bm25_all.groupby("qid")))
        dense_by_qid = dict(tuple(dense_all.groupby("qid")))

        routes = []
        for qid, query in zip(topics["qid"], topics["query"]):
            bm25_res = bm25_by_qid.get(qid)
            dense_res = dense_by_qid.get(qid)
            if bm25_res is None or dense_res is None:
                routes.append(self.default_label)
                continue
            routes.append(self._decide(qid, query, bm25_res, dense_res))
        return routes

    def transformer(self):
        return pt.apply.generic(
            lambda df: df.assign(route=self.route_batch(df))
        )
