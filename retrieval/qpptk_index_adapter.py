"""
Adapter that lets the qpptk (QPP-EnhancedEval) post-retrieval predictors
(Clarity, NQC, WIG, SMV, ...) run directly on top of an existing PyTerrier
BM25 index, without touching the original index and without needing the
LMDB-based `IndexDB` that qpptk normally expects.

Why this is needed
-------------------
`qpptk.post_retrieval_predictors.LocalManagerPredictorPost.calc_clarity` /
`.calc_nqc` don't actually care about the *type* of the index object they
receive (`IndexDB`, `IndexText`, ...) -- they only call a handful of methods
on it (`get_term_record`, `get_term_cf`, `.total_terms`, `get_terms_cf_vec`,
`get_mat_by_docs`, `get_doc_len_vec`, `get_doc_ids_by_name`, ...).

qpptk already ships an index class that implements exactly that interface on
top of a *PyTerrier* index: `qpptk.IndexTerrier` (see
external_qpptk/QPP-EnhancedEval/code/qpptk/qpptk/load_terrier_index.py). It
is even the default index used internally by
`qpptk.retrieval_local_manager.LocalManagerRetrieval`. So no new "fake
index" needs to be built from scratch -- we just need to point `IndexTerrier`
at our own `index_3docs` folder.

`IndexTerrier` is read-only with respect to the Terrier index itself: the
first time it runs (`read_only=False`) it *reads* `data.properties` and
writes a handful of derived cache files (`stats_dict.pkl`, `terms_dict.pkl`,
`docs_dict.pkl`, `full_terms_postings_mat.npz`, `full_terms_mapping.pkl`)
into a `stats_index_path` directory of your choosing. It never writes into
the original Terrier index directory. Here we always point
`stats_index_path` at a sibling cache folder
(e.g. `index_3docs_qpptk_cache/`), so the original `index_3docs/` produced by
`BM25Retriever.build_index` is left completely untouched -- this cache
folder *is* the "different version of the index" you asked for.

The only two things qpptk's own code needs that we don't want (because they
pull in the `tira` package, which isn't part of this project's
dependencies) are patched/re-implemented here:
  * `IndexTerrier.init_pt_index` (imports `tira.third_party_integrations`)
  * query tokenisation matching the index vocabulary
    (`qpptk.parse_queries.QueryParserJsonl` also imports `tira`)

Both are trivial to redo with plain PyTerrier/pyjnius calls, see
`IndexTerrierNoTira` and `TerrierQueryTokenizer` below.

One-time setup required before this module works
--------------------------------------------------
qpptk's `Config` singleton (external_qpptk/QPP-EnhancedEval/code/qpptk/qpptk/config.py)
is populated at *import time* from
`external_qpptk/QPP-EnhancedEval/code/qpptk/qpptk/config.toml`, and it
insists that `environment.paths.root_dir` already exists on disk (it is
opened with `create_if_not=False`). The checked-in `config.toml` points
`root_dir` at `~/repos/`, which almost certainly doesn't exist on this
machine, so `import qpptk` would currently crash. Point it at something that
does exist, e.g. this project's root:

    [environment.paths]
    root_dir = "/home/francesco/query_routing"
    results_dir = "external_qpptk/qpptk_runtime/results"
    db_dir = "external_qpptk/qpptk_runtime/db"
    # leave terrier_index_dir / text_index_dir / ciff_index_file commented out,
    # we pass our own index path directly instead of using Config for it
    jsonl_queries_file = "external_qpptk/qpptk_runtime/dummy_queries.jsonl"
    qrel_file = "external_qpptk/qpptk_runtime/dummy.qrels"

`results_dir` / `db_dir` get auto-created under `root_dir` the first time
`qpptk` is imported -- they are only used internally by qpptk for logging /
its own DB index and are irrelevant to the code in this file, but the config
loader requires the keys to be present and `root_dir` to exist.
"""
import logging
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pyterrier as pt
from scipy import sparse

from qpptk import (IndexTerrier, LocalManagerPredictorPost, LocalManagerRetrieval,
                   Config, pickle_load_obj)

# NOTE: `jnius` (autoclass/cast) is deliberately imported lazily, inside the
# functions that need it, and only *after* pyterrier has had a chance to
# start the JVM itself (via pt.java.init() / pt.IndexRef.of() / etc).
# `import jnius` at module scope starts a bare JVM with no classpath as a
# side effect of `jnius/reflect.py`; if that happens before pyterrier's own
# `pt.java.init()` runs, PyTerrier's later attempt to configure the
# classpath fails with "VM is already running, can't set classpath/options".
# qpptk's own `parse_queries.QueryParserJsonl` follows the same lazy-import
# pattern for the same reason.

logger = logging.getLogger(__name__)

CACHE_DIR_SUFFIX = "_qpptk_cache"


class IndexTerrierNoTira(IndexTerrier):
    """
    qpptk.IndexTerrier without the hard dependency on the `tira` package,
    and without its two pathological lazy initialisations.

    Upstream's `_generate_doc_len_vector` walks all documents to build, in
    pure Python: a structured array with an `object` column for the doc
    names, a sort over it, and a dict keyed by every doc name. On a
    collection the size of MS MARCO that is ~40 minutes of single-threaded
    work -- and it is kept only in memory, so every process pays it again.

    All it is ultimately needed for is mapping the ~10 docnos of a result
    list to internal doc ids, which Terrier's own meta index does directly
    through a reverse lookup. The overrides below keep the cheap numeric
    doc-length vector and drop the rest.
    """

    def init_pt_index(self):
        _index_file = os.path.join(self.index_dir, "data.properties")
        if not os.path.isfile(_index_file):
            raise FileNotFoundError(f"The file {_index_file} doesn't exist")
        index_ref = pt.IndexRef.of(_index_file)
        return pt.IndexFactory.of(index_ref)

    @property
    def pt_index(self):
        """The PyTerrier index, opened on demand for meta lookups."""
        if getattr(self, "_pt_index", None) is None:
            self._pt_index = self.init_pt_index()
        return self._pt_index

    def _generate_doc_len_vector(self):
        # Numeric only, vectorised: seconds instead of tens of minutes.
        n = len(self.docs_records)
        ids = np.fromiter(self.docs_records.keys(), dtype=np.int64, count=n)
        lens = np.fromiter((r.doc_len for r in self.docs_records.values()),
                           dtype=np.uint32, count=n)
        vec = np.zeros(int(ids.max()) + 1, dtype=np.uint32)
        vec[ids] = lens
        self.doc_len_vec = vec
        # Deliberately not built; see the class docstring.
        self.doc_name_vec = None
        self.doc_name_id_dict = None
        return self.doc_len_vec, None, None

    def get_doc_ids_by_name(self, names_vec):
        """docno -> internal doc id, via Terrier's reverse meta lookup
        (IterDictIndexer indexes docno with meta_reverse enabled)."""
        meta = self.pt_index.getMetaIndex()
        return np.array([meta.getDocument("docno", str(n)) for n in names_vec],
                        dtype=np.int64)

    def initialize_full_postings_sparse_mat(self, generate):
        """
        Works around a bug upstream: the full postings matrix is written
        with `sparse.save_npz(...)` but read back with `pickle_load_obj`,
        which appends ".pkl" to the filename. It therefore looks for
        `full_terms_postings_mat.npz.pkl`, never finds it, and either
        rebuilds the matrix from scratch or raises -- so the cache is never
        actually reused. Load it with the matching scipy call instead.
        """
        mat_file = os.path.join(self.stats_index_dir, "full_terms_postings_mat.npz")
        map_file = os.path.join(self.stats_index_dir, "full_terms_mapping.pkl")
        if os.path.isfile(mat_file) and os.path.isfile(map_file):
            self.terms_postings_mat = sparse.load_npz(mat_file)
            self.terms_mapping_in_mat = pickle_load_obj(map_file)
            return
        return super().initialize_full_postings_sparse_mat(generate)


class TerrierQueryTokenizer:
    """
    Tokenizes/stems a raw query string the same way the given Terrier index
    was built (same Tokeniser + term pipeline, e.g. Porter stemmer), so the
    resulting terms match the index vocabulary that qpptk's predictors look
    up. Stopwords are *not* removed here on purpose: stopword terms will
    simply come back out-of-vocabulary (df=cf=0) and get dropped naturally
    by `LocalManagerPredictorPost` / `LocalManagerRetrieval`, exactly like
    any other OOV term.
    """

    def __init__(self, terrier_index_dir):
        if not pt.java.started():
            pt.java.init()
        from jnius import autoclass, cast  # see note at top of module

        terrier_index_dir = str(terrier_index_dir)
        index_ref = pt.IndexRef.of(os.path.join(terrier_index_dir, "data.properties"))
        pt_index = pt.IndexFactory.of(index_ref)
        props = cast("org.terrier.structures.PropertiesIndex", pt_index).getProperties()
        pipelines = [p.strip() for p in props.getProperty("termpipelines", "").split(",") if p.strip()]
        pipelines = [p for p in pipelines if p.lower() != "stopwords"]
        if len(pipelines) > 1:
            raise ValueError(f"Unsupported multi-stage term pipeline: {pipelines}")
        if pipelines:
            stemmer_obj = autoclass("org.terrier.terms." + pipelines[0])()
            self._stem = lambda t: stemmer_obj.stem(t.strip()).strip()
        else:
            self._stem = lambda t: t.strip()
        self._tokeniser = autoclass("org.terrier.indexing.tokenisation.Tokeniser").getTokeniser()

    def stem(self, term: str) -> str:
        """Single term through the index's own stemmer. Needed by anything
        that looks a term up in the Terrier lexicon, since the index stores
        stemmed forms ('run', not 'running')."""
        return self._stem(str(term))

    def tokens(self, text: str) -> list:
        """The query as a list of index-matching terms: Terrier's own
        tokeniser followed by the index's stemmer, so the forms are exactly
        the ones stored in the lexicon."""
        tokens = [self._stem(str(t)) for t in self._tokeniser.getTokens(str(text))]
        return [t for t in tokens if t]

    def tokenize_query(self, text: str) -> dict:
        """Returns {stemmed_term: count_in_query}, e.g. {'organ': 1, 'crime': 1}"""
        return dict(Counter(self.tokens(text)))


class _SingleQueryContainer:
    """Minimal stand-in for qpptk's QueryParserText/Jsonl, for a single already-tokenized query."""

    def __init__(self, term_weights: dict):
        self._term_weights = term_weights

    def get_query(self, qid):
        return dict(self._term_weights)


def _cache_dir_for(terrier_index_dir) -> Path:
    terrier_index_dir = Path(terrier_index_dir)
    return terrier_index_dir.parent / f"{terrier_index_dir.name}{CACHE_DIR_SUFFIX}"


def _cache_is_complete(cache_dir: Path) -> bool:
    required = [
        "stats_dict.pkl", "terms_dict.pkl", "docs_dict.pkl",
        "full_terms_postings_mat.npz", "full_terms_mapping.pkl",
    ]
    return all((cache_dir / f).is_file() for f in required)


_INDEX_CACHE = {}
_TOKENIZER_CACHE = {}


def get_qpp_index(terrier_index_dir, cache_dir=None) -> IndexTerrierNoTira:
    """
    Returns a qpptk-compatible index wrapping the existing PyTerrier BM25
    index at `terrier_index_dir`. The original index is never modified;
    derived stats/postings caches are written to `cache_dir` (defaults to
    a sibling `<terrier_index_dir>_qpptk_cache` folder). Cheap to call
    repeatedly: results are memoized in-process and the on-disk cache is
    reused across runs once generated.
    """
    terrier_index_dir = str(terrier_index_dir)
    cache_dir = Path(cache_dir) if cache_dir else _cache_dir_for(terrier_index_dir)
    key = (terrier_index_dir, str(cache_dir))
    if key in _INDEX_CACHE:
        cached = _INDEX_CACHE[key]
        # Failures are cached too. Without this, a broken index would be
        # rebuilt from scratch for EVERY query -- hundreds of MB of pickles
        # reloaded each time -- while the caller's try/except quietly
        # turned each failure into a None feature.
        if isinstance(cached, Exception):
            raise cached
        return cached

    cache_dir.mkdir(parents=True, exist_ok=True)
    read_only = _cache_is_complete(cache_dir)
    if not read_only:
        logger.info(f"Generating qpptk index cache for {terrier_index_dir} in {cache_dir} (first run only)")
    try:
        index = IndexTerrierNoTira(terrier_index_dir=terrier_index_dir,
                                   stats_index_path=str(cache_dir),
                                   read_only=read_only)
    except Exception as e:
        _INDEX_CACHE[key] = e
        raise
    _INDEX_CACHE[key] = index
    return index


def get_query_tokenizer(terrier_index_dir) -> TerrierQueryTokenizer:
    terrier_index_dir = str(terrier_index_dir)
    if terrier_index_dir not in _TOKENIZER_CACHE:
        _TOKENIZER_CACHE[terrier_index_dir] = TerrierQueryTokenizer(terrier_index_dir)
    return _TOKENIZER_CACHE[terrier_index_dir]


def _build_results_vec(pt_results_df):
    """[[docNo, docScore], ...] array, as expected by LocalManagerRetrieval.generate_rm"""
    return np.array(list(zip(pt_results_df["docno"].tolist(), pt_results_df["score"].astype(float).tolist())),
                    dtype=object)


def _idf(df, n_docs):
    return math.log((n_docs + 1) / (df + 1))


def _avg_prf_idf(qpp_index, p_w_rm):
    """
    Average IDF of the pseudo-relevance-feedback (PRF) expansion terms in
    `p_w_rm` (a qpptk RM array with 'term_id'/'term_score' fields, as
    returned by LocalManagerRetrieval.generate_rm/rm_construction). Reuses
    qpptk's term-id -> term string reverse mapping that IndexTerrier builds
    while indexing the full postings matrix.
    """
    reverse_mapping = qpp_index.terms_mapping_in_mat.get("reverse_mapping")
    if not reverse_mapping or len(p_w_rm) == 0:
        return None
    n_docs = qpp_index.number_of_docs
    idfs = []
    for term_id in p_w_rm["term_id"]:
        term = reverse_mapping[int(term_id)]
        term_record = qpp_index.get_term_record(term)
        if term_record is None:
            continue
        idfs.append(_idf(term_record.df, n_docs))
    return float(np.mean(idfs)) if idfs else None


def compute_uniform_clarity(qid, query_text, pt_results_df, terrier_index_dir, fb_terms=None):
    """
    Clarity computed from a UNIFORM-weight relevance model over the top-k
    retrieved documents.

    Why this exists next to compute_post_retrieval_qpp_features(): qpptk's
    rm_construction() weights each pseudo-relevant document by
    exp(doc_score), because it assumes the scores are query-likelihood
    log-probabilities. That makes the resulting RM -- and therefore clarity
    -- depend on the *scale* of the scores it was fed. BM25 scores (gaps of
    order 1) produce a skewed RM, while dense cosine scores (gaps of a few
    hundredths) produce an almost perfectly flat one, for reasons that have
    nothing to do with query difficulty. Comparing the two would be
    meaningless.

    Passing a constant score for every document makes exp() return the same
    value for all of them, so after normalisation each document weighs 1/k:
    a uniform-weight RM1, reusing qpptk's reference implementation
    unchanged. Clarity then depends only on WHICH documents were retrieved,
    which is comparable across retrievers.

    NOTE: compute_post_retrieval_qpp_features() above is deliberately left
    untouched -- the `clarity` feature consumed by the feature extractor
    keeps its original score-weighted definition.

    :return: float, or None if clarity can't be computed for this query.
    """
    try:
        pt_results_df = pt_results_df.sort_values("rank")
        if len(pt_results_df) < 2:
            logger.warning(f"qid={qid}: fewer than 2 retrieved docs, skipping uniform clarity")
            return None

        qpp_index = get_qpp_index(terrier_index_dir)
        tokenizer = get_query_tokenizer(terrier_index_dir)
        term_weights = tokenizer.tokenize_query(query_text)
        if not any(qpp_index.get_term_record(t) for t in term_weights):
            logger.warning(f"qid={qid}: all query terms are out-of-vocabulary, skipping uniform clarity")
            return None

        query_obj = _SingleQueryContainer(term_weights)
        results_df = pt_results_df.rename(columns={"docno": "docNo", "score": "docScore"})[["docNo", "docScore"]]
        results_df.insert(0, "qid", qid)
        results_df = results_df.set_index("qid")

        post = LocalManagerPredictorPost(index_obj=qpp_index, query_obj=query_obj, qid=qid, results_df=results_df)

        ret = LocalManagerRetrieval(index_obj=qpp_index, query_obj=query_obj, qid=qid)
        # Constant score -> uniform document weights in the RM (see above).
        results_vec = np.array(list(zip(pt_results_df["docno"].tolist(),
                                        [0.0] * len(pt_results_df))), dtype=object)
        p_w_rm = ret.generate_rm(results_vec)
        n_terms = min(fb_terms or Config.CLARITY_FB_TERMS, len(p_w_rm))
        if n_terms <= 0:
            return None
        # calc_clarity only reads the RM and the index statistics, not the
        # retrieval scores, so it is safe to reuse here.
        return float(post.calc_clarity(p_w_rm[:n_terms]))
    except Exception:
        logger.exception(f"qid={qid}: failed to compute uniform clarity, returning None")
        return None


def compute_post_retrieval_qpp_features(qid, query_text, pt_results_df, terrier_index_dir,
                                        nqc_list_size=None, clarity_list_size=None, clarity_fb_terms=None):
    """
    Computes Clarity, NQC and PRF-IDF for a single query using qpptk's
    reference implementation, on top of the existing BM25 index/results.

    PRF-IDF ("idf of pseudo-relevance docs"): treats the retrieved
    `pt_results_df` documents as pseudo-relevant (the standard PRF
    assumption also underlying Clarity/NQC themselves), builds the same RM1
    relevance model used for Clarity from them, and averages the corpus IDF
    of its top `clarity_fb_terms` expansion terms. It's the post-retrieval,
    PRF-expanded counterpart of the query-side avg_idf in
    feature_extractor.idf_features -- same IDF formula
    (log((N+1)/(df+1))), but computed over terms characteristic of the
    pseudo-relevant document set instead of the raw query terms.

    :param qid: any string/id, only used as an internal dict key
    :param query_text: the raw query string (will be tokenized/stemmed to match the index)
    :param pt_results_df: PyTerrier retrieval results for this query only
                          (output of `retriever.search(query_text)`), needs
                          the standard 'docno'/'score'/'rank' columns
    :param terrier_index_dir: path to the existing BM25 index (e.g. BM25Retriever().index_path)
    :param nqc_list_size / clarity_list_size / clarity_fb_terms: override the
        qpptk config.toml defaults (nqc_list_size=100, clarity_list_size=1000,
        clarity_fb_terms=100 by default); automatically capped to the number
        of retrieved documents you actually have. clarity_fb_terms also
        controls how many PRF expansion terms prf_idf averages over.
    :return: {'clarity': float or None, 'nqc': float or None, 'prf_idf': float or None}
    """
    result = {"clarity": None, "nqc": None, "prf_idf": None}
    try:
        pt_results_df = pt_results_df.sort_values("rank")
        if len(pt_results_df) < 2:
            logger.warning(f"qid={qid}: fewer than 2 retrieved docs, skipping post-retrieval QPP features")
            return result

        qpp_index = get_qpp_index(terrier_index_dir)
        tokenizer = get_query_tokenizer(terrier_index_dir)
        term_weights = tokenizer.tokenize_query(query_text)
        in_vocab_terms = {t: w for t, w in term_weights.items() if qpp_index.get_term_record(t)}
        if not in_vocab_terms:
            logger.warning(f"qid={qid}: all query terms are out-of-vocabulary, skipping post-retrieval QPP features")
            return result

        query_obj = _SingleQueryContainer(term_weights)
        results_df = pt_results_df.rename(columns={"docno": "docNo", "score": "docScore"})[["docNo", "docScore"]]
        results_df.insert(0, "qid", qid)
        results_df = results_df.set_index("qid")

        post = LocalManagerPredictorPost(index_obj=qpp_index, query_obj=query_obj, qid=qid, results_df=results_df)
        nqc_n = min(nqc_list_size or Config.NQC_LIST_SIZE, len(pt_results_df))
        result["nqc"] = float(post.calc_nqc(nqc_n))

        ret = LocalManagerRetrieval(index_obj=qpp_index, query_obj=query_obj, qid=qid)
        results_vec = _build_results_vec(pt_results_df)
        clarity_n = min(clarity_list_size or Config.CLARITY_LIST_SIZE, len(results_vec))
        # Same RM (pseudo-relevance model over the top clarity_n "relevant"
        # docs) feeds both clarity and prf_idf below.
        p_w_rm = ret.generate_rm(results_vec[:clarity_n])
        fb_terms = min(clarity_fb_terms or Config.CLARITY_FB_TERMS, len(p_w_rm))
        if fb_terms > 0:
            top_terms = p_w_rm[:fb_terms]
            result["clarity"] = float(post.calc_clarity(top_terms))
            result["prf_idf"] = _avg_prf_idf(qpp_index, top_terms)
    except Exception:
        logger.exception(f"qid={qid}: failed to compute post-retrieval QPP features, returning None")
    return result
