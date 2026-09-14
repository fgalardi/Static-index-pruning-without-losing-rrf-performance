"""
Registry of the BEIR collections used for the zero-shot generalization
experiment, plus the conversion from BEIR's dicts to the dataframes
PyTerrier expects.

NOTE: this module must NOT be called `collections.py` -- that shadows the
Python standard library module of the same name. Scripts run as
`python data/xxx.py` put `data/` at the front of sys.path, so the stdlib
`collections` import inside functools would resolve here instead, breaking
the interpreter with a circular-import error.

Collection choice: the six smallest BEIR datasets that still span clearly
different domains (scientific, biomedical, financial, argumentative). The
cost driver in this experiment is dense indexing, and the Wikipedia-based
collections (nq, hotpotqa, fever, climate-fever, dbpedia-entity) are in the
millions of passages -- each would cost more to encode than all six of
these combined.

Two datasets from the BEIR list are deliberately absent:
  * msmarco -- too large to index for the value of one more row, now that it
    is no longer the training collection either.
  * cqadupstack -- it's 12 sub-forums that BEIR convention averages over,
    a disproportionate amount of plumbing for one row in the results table.

NFCorpus is a third case and is handled differently. It used to be one of
the zero-shot targets, back when the routers were trained on MS MARCO; it is
now the training collection, so it cannot be part of a zero-shot claim. It
stays reachable through ALL_COLLECTIONS -- the in-domain row is what the
transfer numbers are read against, and a table without it says nothing --
but it is out of the default target list, so it can never be averaged into
the zero-shot figure by accident.
"""
from pathlib import Path

import pandas as pd
from beir.datasets.data_loader import GenericDataLoader

BASE = Path(__file__).resolve().parent.parent
BEIR_ROOT = BASE / "data" / "beir_datasets"
INDEX_ROOT = BASE / "indexes"
RESULTS_ROOT = BASE / "results"

# The collection the routers are trained on: in-domain, never a zero-shot
# target. Kept as a name rather than a bare string in the lists below so the
# two roles cannot drift apart if the training collection changes again.
TRAINING_COLLECTION = "nfcorpus"

# The zero-shot targets: nothing here was seen during training.
ZERO_SHOT_COLLECTIONS = ["scifact", "fiqa", "arguana", "scidocs", "trec-covid"]

# Everything the runner will accept on --only, training collection included,
# so the in-domain reference row can be produced by the same code path as
# the targets -- but only when asked for by name.
ALL_COLLECTIONS = ZERO_SHOT_COLLECTIONS + [TRAINING_COLLECTION]


class Collection:
    """All per-collection paths in one place."""

    def __init__(self, name):
        self.name = name
        self.beir_dir = BEIR_ROOT / name
        self.bm25_index = INDEX_ROOT / name / "terrier"
        self.flex_index = INDEX_ROOT / name / "dense.flex"
        results_dir = RESULTS_ROOT / name
        self.results_dir = results_dir
        self.runs_dir = results_dir / "runs"
        self.labels_path = results_dir / "labeled_queries.parquet"
        self.features_path = results_dir / "features.parquet"
        self.metrics_path = results_dir / "per_query_metrics.csv"

    def ensure_dirs(self):
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.bm25_index.parent.mkdir(parents=True, exist_ok=True)

    def __repr__(self):
        return f"Collection({self.name!r})"


BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


def ensure_downloaded(name):
    """
    BEIR ships as zip archives that GenericDataLoader expects already
    unpacked; nothing in the library fetches them for you. Downloads once
    and returns the directory, so a re-run is a no-op.
    """
    target = BEIR_ROOT / name
    if target.exists():
        return target
    from beir import util
    BEIR_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {name} into {BEIR_ROOT}")
    util.download_and_unzip(BEIR_URL.format(name=name), str(BEIR_ROOT))
    return target


def load_beir_as_frames(name, split="test"):
    """
    BEIR's three dicts -> the three dataframes the rest of the project uses.

    Title and body are concatenated into a single `text` field, which is the
    standard BEIR convention for lexical indexing.

    :return: (corpus_df[docno,text], topics_df[qid,query], qrels_df[qid,docno,label])
    """
    corpus, queries, qrels = GenericDataLoader(str(ensure_downloaded(name))).load(split=split)

    corpus_df = pd.DataFrame([
        {"docno": str(docno), "text": f"{doc.get('title', '')} {doc.get('text', '')}".strip()}
        for docno, doc in corpus.items()])

    topics_df = pd.DataFrame([
        {"qid": str(qid), "query": text} for qid, text in queries.items()])

    qrels_df = pd.DataFrame([
        {"qid": str(qid), "docno": str(docno), "label": int(rel)}
        for qid, docs in qrels.items() for docno, rel in docs.items()])

    return corpus_df, topics_df, qrels_df
