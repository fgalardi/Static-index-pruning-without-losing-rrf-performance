"""
How much of the training-label noise comes from unjudged near-duplicates?

MS MARCO train has about one judged passage per query. When the collection
contains a second passage that says the same thing and nobody judged it, a
retriever that ranks the twin first scores zero -- it is punished for a
correct result. The label built on that score then records the wrong
winner. This script measures how often that actually happens, and how many
labels it changes.

Method, per query:
  1. retrieve the top-DEPTH with BM25 and with the dense retriever;
  2. take the union of the two lists, minus the judged passage itself;
  3. compare every candidate against the judged passage;
  4. mark as a near-duplicate whatever passes BOTH a lexical and a dense
     test (see below);
  5. recompute nDCG@10 for both systems with the near-duplicates counted as
     relevant, and see whether the label changes.

Two design choices matter, and both are about not rigging the answer.

The dense comparison uses all-MiniLM-L6-v2, NOT the E5 model under
evaluation. Measuring similarity in the same space the dense retriever
ranks in would systematically favour it: whatever E5 returns is, by
construction, close to the query in that space. A judge from a different
family removes that circularity.

A candidate must pass the lexical test AND the dense test. Dense
similarity alone drifts into "related topic"; term containment alone fires
on boilerplate. The conjunction keeps essentially only passages that say
the same thing in the same words -- which is the failure mode being
measured, not a general relevance re-judgement.

What comes out is a LOWER BOUND: only duplicates the retrievers actually
returned can be seen here. Duplicates sitting at rank 400 are invisible and
harmless to the label anyway.
"""
import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.bm25_retriever import BM25Retriever
from retrieval.biencoder_retriever import BiEncoderRetriever
from data.dataset_loader import load_msmarco_queries, load_msmarco_qrels
from data.label_generator import MSMARCO_DIR, EPSILON

# Retrieval depth. 10 because the label is built on nDCG@10: a duplicate
# below rank 10 cannot affect it.
DEPTH = 10

# A candidate counts as a near-duplicate only if it clears both.
COS_THRESHOLD = 0.90
CONTAINMENT_THRESHOLD = 0.70

# Pairs above this are written to the pair-level output, so the two
# thresholds above can be re-tuned afterwards without re-running anything.
PREFILTER_COS = 0.70

# Deliberately not ./e5-base-v2 -- see the module docstring.
JUDGE_MODEL = "./all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
EMBED_BATCH = 256


def _retrieve(retriever, queries_df, depth, chunk_size=CHUNK_SIZE, label=""):
    """qid -> ranked docnos, 1-based rank, as a long dataframe."""
    parts = []
    for start in range(0, len(queries_df), chunk_size):
        chunk = queries_df.iloc[start:start + chunk_size]
        res = retriever.transform(chunk)
        if len(res):
            # Re-based per query: PyTerrier ranks from 0, but don't depend
            # on the convention.
            res = res.assign(rank1=res["rank"] - res.groupby("qid")["rank"].transform("min") + 1)
            parts.append(res[["qid", "docno", "rank1"]])
        print(f"  {label} {min(start + chunk_size, len(queries_df))}/{len(queries_df)}", flush=True)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["qid", "docno", "rank1"])


def _load_texts(collection_path, wanted):
    """Streams collection.tsv once and keeps only the passages needed.

    The collection is ~8.8M passages; reading it into a dataframe would
    cost several GB for the handful of documents this script looks at.
    """
    texts = {}
    with open(collection_path, encoding="utf-8") as handle:
        for line in handle:
            docno, _, text = line.partition("\t")
            if docno in wanted:
                texts[docno] = text.rstrip("\n")
                if len(texts) == len(wanted):
                    break
    missing = len(wanted) - len(texts)
    if missing:
        print(f"  WARNING: {missing} docnos not found in {collection_path}")
    return texts


def _content_tokens(text):
    """Lowercased alphanumeric tokens of length > 2. Crude on purpose: the
    test only has to separate 'same passage reworded' from 'different
    passage', and a stemmer would blur that line rather than sharpen it."""
    return {t for t in "".join(c if c.isalnum() else " " for c in text.lower()).split()
            if len(t) > 2}


def _containment(a, b):
    """|A n B| / min(|A|, |B|) -- the overlap coefficient, not Jaccard.

    A near-duplicate is often the same passage with an extra sentence
    bolted on. Jaccard punishes that asymmetry; containment doesn't, which
    is what we want here."""
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def ndcg_at_10(ranked_docnos, relevant):
    """Binary-gain nDCG@10, same convention as trec_eval's ndcg_cut_10."""
    dcg = sum(1.0 / math.log2(i + 2)
              for i, docno in enumerate(ranked_docnos[:10]) if docno in relevant)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), 10)))
    return dcg / idcg if idcg else 0.0


def label_from(ndcg_bm25, ndcg_semantic, epsilon):
    """Same rule as data/label_generator.generate_labels: symmetric margin,
    near-ties get no label."""
    gap = ndcg_bm25 - ndcg_semantic
    if abs(gap) <= epsilon:
        return "tie"
    return "bm25" if gap > 0 else "semantic"


def analyse(queries_df, qrels_df, collection_path, depth=DEPTH, epsilon=EPSILON,
            cos_threshold=COS_THRESHOLD, containment_threshold=CONTAINMENT_THRESHOLD,
            bm25=None, biencoder=None, encoder=None):
    gold = (qrels_df[qrels_df["label"] > 0]
            .groupby("qid")["docno"].apply(set).to_dict())
    queries_df = queries_df[queries_df["qid"].isin(gold)]

    print(f"{len(queries_df)} queries, depth {depth}")
    runs = {
        "bm25": _retrieve((bm25 or BM25Retriever()).retriever(depth), queries_df,
                          depth, label="bm25"),
        "semantic": _retrieve((biencoder or BiEncoderRetriever()).retriever(depth),
                              queries_df, depth, label="dense"),
    }
    ranked = {name: {qid: list(group.sort_values("rank1")["docno"])
                     for qid, group in run.groupby("qid")}
              for name, run in runs.items()}

    wanted = set().union(*gold.values())
    for run in runs.values():
        wanted |= set(run["docno"])
    print(f"loading {len(wanted)} passages from the collection")
    texts = _load_texts(collection_path, wanted)

    # One encoder pass over every passage involved, rather than per query.
    from sentence_transformers import SentenceTransformer
    model = encoder or SentenceTransformer(JUDGE_MODEL)
    docnos = [d for d in wanted if d in texts]
    print(f"encoding {len(docnos)} passages with {JUDGE_MODEL}")
    matrix = model.encode([texts[d] for d in docnos], batch_size=EMBED_BATCH,
                          normalize_embeddings=True, show_progress_bar=True)
    embedding = {d: v for d, v in zip(docnos, np.asarray(matrix))}
    tokens = {d: _content_tokens(texts[d]) for d in docnos}

    pair_rows, query_rows = [], []
    for qid in queries_df["qid"]:
        gold_docnos = [d for d in gold[qid] if d in embedding]
        if not gold_docnos:
            continue
        lists = {name: ranked[name].get(qid, []) for name in runs}
        candidates = {d for docs in lists.values() for d in docs} - set(gold_docnos)

        duplicates = set()
        for docno in candidates:
            if docno not in embedding:
                continue
            best_cos, best_con = 0.0, 0.0
            for g in gold_docnos:
                cos = float(np.dot(embedding[docno], embedding[g]))
                con = _containment(tokens[docno], tokens[g])
                if cos > best_cos:
                    best_cos, best_con = cos, con
            if best_cos < PREFILTER_COS:
                continue
            is_dup = best_cos >= cos_threshold and best_con >= containment_threshold
            pair_rows.append({"qid": qid, "docno": docno, "cosine": best_cos,
                              "containment": best_con, "near_duplicate": is_dup})
            if is_dup:
                duplicates.add(docno)

        relevant = set(gold_docnos)
        expanded = relevant | duplicates

        before = {name: ndcg_at_10(lists[name], relevant) for name in runs}
        after = {name: ndcg_at_10(lists[name], expanded) for name in runs}
        label_before = label_from(before["bm25"], before["semantic"], epsilon)
        label_after = label_from(after["bm25"], after["semantic"], epsilon)

        # Where does the first duplicate sit relative to the judged
        # passage? A duplicate ABOVE the gold is the damaging case: the
        # system found the right content and was scored as if it hadn't.
        above = {}
        for name, docs in lists.items():
            gold_rank = next((i for i, d in enumerate(docs) if d in relevant), None)
            dup_ranks = [i for i, d in enumerate(docs) if d in duplicates]
            above[name] = sum(1 for r in dup_ranks
                              if gold_rank is None or r < gold_rank)

        query_rows.append({
            "qid": qid,
            "n_duplicates": len(duplicates),
            "dups_above_gold_bm25": above["bm25"],
            "dups_above_gold_semantic": above["semantic"],
            "ndcg_bm25": before["bm25"], "ndcg_semantic": before["semantic"],
            "ndcg_bm25_expanded": after["bm25"], "ndcg_semantic_expanded": after["semantic"],
            "label": label_before, "label_expanded": label_after,
        })

    return pd.DataFrame(query_rows), pd.DataFrame(pair_rows)


def report(per_query):
    n = len(per_query)
    if not n:
        print("no queries analysed")
        return

    with_dup = per_query["n_duplicates"] > 0
    above = ((per_query["dups_above_gold_bm25"] > 0)
             | (per_query["dups_above_gold_semantic"] > 0))

    print("\n" + "=" * 70)
    print("UNJUDGED NEAR-DUPLICATES IN THE TOP-10")
    print("=" * 70)
    print(f"queries analysed                                  {n}")
    print(f"with >=1 unjudged near-duplicate retrieved        {with_dup.sum()} "
          f"({with_dup.mean():.1%})")
    print(f"with a near-duplicate ABOVE the judged passage    {above.sum()} "
          f"({above.mean():.1%})")
    print(f"  ... for BM25                                    "
          f"{(per_query['dups_above_gold_bm25'] > 0).mean():.1%}")
    print(f"  ... for the dense retriever                     "
          f"{(per_query['dups_above_gold_semantic'] > 0).mean():.1%}")
    print(f"mean duplicates per query (over all queries)      "
          f"{per_query['n_duplicates'].mean():.3f}")

    print("\n" + "=" * 70)
    print("EFFECT ON THE LABEL")
    print("=" * 70)
    changed = per_query["label"] != per_query["label_expanded"]
    decided = per_query["label"] != "tie"
    flipped = decided & (per_query["label_expanded"] != "tie") & changed
    lost = decided & (per_query["label_expanded"] == "tie")
    gained = (~decided) & (per_query["label_expanded"] != "tie")

    print(f"labels that change                                {changed.sum()} "
          f"({changed.mean():.1%})")
    print(f"  winner flips outright                           {flipped.sum()} "
          f"({flipped.mean():.1%})")
    print(f"  decided -> near-tie (label lost)                {lost.sum()} "
          f"({lost.mean():.1%})")
    print(f"  near-tie -> decided (label gained)              {gained.sum()} "
          f"({gained.mean():.1%})")

    print("\nlabel distribution before -> after")
    comparison = pd.DataFrame({
        "before": per_query["label"].value_counts(normalize=True).round(3),
        "after": per_query["label_expanded"].value_counts(normalize=True).round(3),
    }).fillna(0.0)
    print(comparison.to_string())

    gap_before = (per_query["ndcg_bm25"] - per_query["ndcg_semantic"]).abs()
    gap_after = (per_query["ndcg_bm25_expanded"]
                 - per_query["ndcg_semantic_expanded"]).abs()
    print(f"\nmean |nDCG gap|   before {gap_before.mean():.4f}   "
          f"after {gap_after.mean():.4f}")
    print("\nThis is a LOWER BOUND: duplicates outside the retrieved top-10 "
          "are invisible here.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", default=str(MSMARCO_DIR / "queries.train.tsv"))
    parser.add_argument("--qrels", default=str(MSMARCO_DIR / "qrels.train.tsv"))
    parser.add_argument("--collection", default=str(MSMARCO_DIR / "collection.tsv"))
    parser.add_argument("--sample", type=int, default=5000,
                        help="queries to analyse (0 = all; the full training set "
                             "means encoding millions of passages)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depth", type=int, default=DEPTH)
    parser.add_argument("--epsilon", type=float, default=EPSILON)
    parser.add_argument("--cos", type=float, default=COS_THRESHOLD,
                        help="dense similarity a candidate must reach")
    parser.add_argument("--containment", type=float, default=CONTAINMENT_THRESHOLD,
                        help="term overlap a candidate must reach")
    parser.add_argument("--out-prefix", default="./false_negatives",
                        help="writes <prefix>_per_query.parquet and <prefix>_pairs.parquet")
    args = parser.parse_args()

    queries_df = load_msmarco_queries(args.queries)
    qrels_df = load_msmarco_qrels(args.qrels)
    judged = set(qrels_df["qid"].unique())
    queries_df = queries_df[queries_df["qid"].isin(judged)]
    if args.sample and args.sample < len(queries_df):
        queries_df = queries_df.sample(n=args.sample, random_state=args.seed)

    per_query, pairs = analyse(queries_df, qrels_df, args.collection,
                               depth=args.depth, epsilon=args.epsilon,
                               cos_threshold=args.cos,
                               containment_threshold=args.containment)
    report(per_query)

    per_query.to_parquet(f"{args.out_prefix}_per_query.parquet", index=False)
    pairs.to_parquet(f"{args.out_prefix}_pairs.parquet", index=False)
    print(f"\nwrote {args.out_prefix}_per_query.parquet ({len(per_query)} rows) "
          f"and {args.out_prefix}_pairs.parquet ({len(pairs)} rows)")
    print("The pair file keeps every candidate above cosine "
          f"{PREFILTER_COS}, so the two thresholds can be re-tuned on it "
          "without re-running the retrieval.")


if __name__ == "__main__":
    main()
