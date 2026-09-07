import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyterrier as pt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.bm25_retriever import BM25Retriever
from data.dataset_loader import load_msmarco_queries, load_msmarco_qrels

# ---------------------------------------------------------------------------
# Two labelling functions, one per kind of qrels.
#
# MS MARCO train/dev qrels are SPARSE and BINARY: about one judged passage
# per query. With a single relevant document, nDCG@10 is not really a
# graded measure at all -- it collapses to 1/log2(1+rank) of that one
# passage, or 0 past rank 10. Building labels on it therefore has two
# consequences that have nothing to do with retrieval quality:
#
#   * every query where NEITHER system puts the judged passage in its top 10
#     scores 0-0 and carries no signal, even when one system ranked it 12th
#     and the other 800th. For a first-stage retriever that difference is
#     the whole point, and it is exactly the hard queries that get dropped.
#   * a fixed epsilon means different things at different depths. Rank 1 vs
#     rank 2 is a gap of 0.37 nDCG; rank 9 vs rank 10 is 0.013. A single
#     threshold keeps the former and discards the latter, so it filters by
#     depth rather than by how close the two systems really were.
#
# So for those splits the label is built on the RANK of the relevant
# passage, at depth RANK_DEPTH, through the log-rank difference. It is
# defined for nearly every query, it is continuous, it is monotone with
# nDCG wherever nDCG is defined, and its margin has one meaning everywhere.
#
# TREC DL'19/'20 are different: deep pooled, graded, many judgements per
# topic. There nDCG@10 measures what it is supposed to measure, so those
# splits keep the original nDCG-based labelling.
#
# A third mode attacks the same problem from the other side. Instead of
# changing the measure, it takes MORE measurements of the same information
# need: the query is paraphrased k-1 times, both systems are scored on
# every formulation, and the label comes from the mean paired difference
# together with its standard error. Averaging shrinks the variance that
# comes from the particular wording; it does NOT shrink the variance that
# comes from having one judged passage, which is shared by every variant.
# That residual is exactly why the margin there is a multiple of the
# measured standard error rather than a constant.
# ---------------------------------------------------------------------------

# Depth the rank-based labels look down to. Beyond this the exact rank
# stops mattering: a passage at 1200 and one at 4000 are both lost.
RANK_DEPTH = 1000

# Margin for the rank-based label, in LOG-RANK units. log(2) reads as: a
# system wins the label only if it puts the relevant passage at least twice
# as high as the other one (rank 5 vs 10, rank 50 vs 100). Unlike a fixed
# nDCG margin this means the same thing at every depth.
EPSILON_LOGRANK = math.log(2)

# Margin for the nDCG-based label on the pooled/graded splits. Unchanged.
EPSILON_NDCG = 0.05

# Queries per retrieval batch. At depth 1000 a batch of 2000 queries is
# 2M result rows per retriever, which is the memory ceiling here; the gold
# ranks are reduced out of each batch immediately, so peak usage does not
# grow with the size of the split.
CHUNK_SIZE = 2000

# --- variant-based labelling ----------------------------------------------

# Paraphrases generated per query. The label is computed on the original
# query PLUS these, so there are k = N_VARIANTS + 1 measurements per query.
N_VARIANTS = 5

# Margin in units of the standard error of the mean paired difference: a
# query is labelled only when |mean difference| > Z_MARGIN * SE, i.e. only
# when the winner survives reformulation instead of being an artefact of
# one wording. z is a plain multiplier, not a p-value -- for reference, at
# k = 6 the two-sided Student-t critical values are 1.48 (p<0.20), 2.02
# (p<0.10) and 2.57 (p<0.05). The mean, the dispersion and k are all stored
# in the output, so z can be re-tuned afterwards without re-running
# anything.
Z_MARGIN = 1.0

# Queries per batch in variant mode. Each becomes k topics, so the
# Experiment sees chunk_size * k queries at a time.
VARIANT_CHUNK_SIZE = 500

# Queries per forward pass of the paraphraser. It emits N_VARIANTS
# sequences per input, so this is the GPU-memory knob.
PARAPHRASE_BATCH_SIZE = 64

# Separator between a query id and its variant index in the temporary topic
# ids handed to pt.Experiment. "#" cannot occur in an MS MARCO qid.
VARIANT_SEP = "#v"

# The three labelling functions, by the name the splits table and --mode use.
MODES = ("rank", "variants", "ndcg")


# ---------------------------------------------------------------------------
# rank-based labelling (MS MARCO train / dev)
# ---------------------------------------------------------------------------

def _relevant_pairs(qrels_df):
    """The judged-relevant (qid, docno) pairs. Graded qrels are reduced to
    "relevant at all": the rank-based label only asks how far down the
    best relevant passage sits."""
    return qrels_df.loc[qrels_df["label"] > 0, ["qid", "docno"]].drop_duplicates()


def _gold_rank(res, rel):
    """qid -> 1-based rank of the highest-ranked relevant passage in `res`.

    Queries whose relevant passage is not in `res` are simply absent from
    the returned Series; the caller fills them with the miss sentinel.

    The rank column is re-based per query rather than trusted as-is:
    PyTerrier numbers ranks from 0, but a transformer chain that reorders
    or filters results can leave the convention ambiguous. Subtracting the
    per-query minimum makes this correct under either convention.
    """
    if len(res) == 0:
        return pd.Series(dtype="int64")
    rank1 = res["rank"] - res.groupby("qid")["rank"].transform("min") + 1
    hit = res.assign(rank1=rank1).merge(rel, on=["qid", "docno"], how="inner")
    if len(hit) == 0:
        return pd.Series(dtype="int64")
    return hit.groupby("qid")["rank1"].min()


def generate_labels_by_rank(queries_df, qrels_df, epsilon=EPSILON_LOGRANK,
                            depth=RANK_DEPTH, chunk_size=CHUNK_SIZE,
                            bm25=None, biencoder=None):
    """Label each query by which retriever ranks the relevant passage higher.

    :param bm25/biencoder: retriever objects for the collection being
        labelled. Default to the MS MARCO indexes.

    Returns the queries joined with `label`, the two gold ranks and their
    log difference. Queries inside the neutral band -- which includes every
    query neither system found within `depth`, since both get the same miss
    rank and a delta of 0 -- are dropped.
    """
    semantic_retriever = (biencoder or BiEncoderRetriever()).retriever(depth)
    bm25_retriever = (bm25 or BM25Retriever()).retriever(depth)
    rel = _relevant_pairs(qrels_df)
    miss = depth + 1

    parts = []
    for start in range(0, len(queries_df), chunk_size):
        chunk = queries_df.iloc[start:start + chunk_size]
        ranks_bm25 = _gold_rank(bm25_retriever.transform(chunk), rel)
        ranks_semantic = _gold_rank(semantic_retriever.transform(chunk), rel)
        part = pd.DataFrame({"qid": chunk["qid"].to_numpy()})
        part["rank_bm25"] = part["qid"].map(ranks_bm25).fillna(miss).astype("int64")
        part["rank_semantic"] = part["qid"].map(ranks_semantic).fillna(miss).astype("int64")
        parts.append(part)
        print(f"  retrieved {min(start + chunk_size, len(queries_df))}/{len(queries_df)}",
              flush=True)

    aggregate = pd.concat(parts, ignore_index=True)

    # Positive delta = the relevant passage sits higher (smaller rank) for
    # the dense retriever, i.e. "semantic" wins. Logs, not raw ranks:
    # moving the gold passage from 100 to 50 is the same improvement as
    # from 2 to 1, and a raw difference would call the first one fifty
    # times more important.
    aggregate["delta"] = (np.log(aggregate["rank_bm25"])
                          - np.log(aggregate["rank_semantic"]))

    decided = aggregate[aggregate["delta"].abs() > epsilon].copy()
    decided["label"] = np.where(decided["delta"] > 0, "semantic", "bm25")

    dropped = len(aggregate) - len(decided)
    both_miss = int(((aggregate["rank_bm25"] == miss)
                     & (aggregate["rank_semantic"] == miss)).sum())
    # The queries an nDCG@10 label scored 0-0 and threw away. Capped at
    # `depth` so the count stays meaningful when labelling with a shallow
    # depth (a smoke run), where the miss sentinel itself is below 10.
    deep_cut = min(10, depth)
    both_deep = int(((aggregate["rank_bm25"] > deep_cut)
                     & (aggregate["rank_semantic"] > deep_cut)).sum())
    print(f"  {len(aggregate)} evaluated, {dropped} dropped as near-ties "
          f"({dropped / max(len(aggregate), 1):.1%}), of which {both_miss} "
          f"had no relevant passage within {depth} for either system")
    print(f"  {both_deep} queries ({both_deep / max(len(aggregate), 1):.1%}) have the "
          f"relevant passage past rank {deep_cut} for both systems: these were the 0-0 "
          f"queries an nDCG@10 label discarded, and {both_deep - both_miss} of them "
          f"are separable here")

    return queries_df.merge(decided[["qid", "label", "rank_bm25", "rank_semantic", "delta"]],
                            on="qid", how="inner")


# ---------------------------------------------------------------------------
# variant-based labelling (MS MARCO train / dev)
# ---------------------------------------------------------------------------

def _build_variants(queries_df, n_variants, batch_size=PARAPHRASE_BATCH_SIZE):
    """(qid, vid, query) rows: the original query plus its paraphrases.

    vid 0 is always the original -- it is the real query, the paraphrases
    are only there to average over. Empty paraphrases and ones that come
    back identical to something already kept are dropped, so a query can
    end up with fewer than n_variants + 1 rows; the count is carried
    through to the label so the standard error uses the right k.
    """
    from data.paraphraser import paraphrase_batch

    qids = queries_df["qid"].tolist()
    texts = queries_df["query"].astype(str).tolist()
    rows = []
    for start in range(0, len(texts), batch_size):
        batch_ids = qids[start:start + batch_size]
        batch_texts = texts[start:start + batch_size]
        for qid, original, group in zip(batch_ids, batch_texts,
                                        paraphrase_batch(batch_texts, n=n_variants)):
            seen = {original.strip().lower()}
            rows.append((qid, 0, original))
            for text in group:
                text = str(text).strip()
                if not text or text.lower() in seen:
                    continue
                seen.add(text.lower())
                rows.append((qid, len(seen) - 1, text))
    return pd.DataFrame(rows, columns=["qid", "vid", "query"])


def _load_or_build_variants(queries_df, n_variants, variants_path):
    """Paraphrasing the whole training set is hours of GPU time, so the
    variants are cached when a path is given."""
    if variants_path and os.path.exists(variants_path):
        variants = pd.read_parquet(variants_path)
        missing = set(queries_df["qid"]) - set(variants["qid"])
        if missing:
            raise ValueError(f"{variants_path} has no variants for {len(missing)} of the "
                             f"queries being labelled -- it was built for a different "
                             f"split or a different --sample. Delete it to regenerate, "
                             f"or point --variants-cache somewhere else.")
        print(f"  reusing {len(variants)} cached variants from {variants_path}")
        return variants

    variants = _build_variants(queries_df, n_variants)
    if variants_path:
        variants.to_parquet(variants_path, index=False)
        print(f"  wrote {variants_path} ({len(variants)} rows)")
    return variants


def generate_labels_by_variants(queries_df, qrels_df, n_variants=N_VARIANTS, z=Z_MARGIN,
                                chunk_size=VARIANT_CHUNK_SIZE, variants_path=None,
                                bm25=None, biencoder=None):
    """Label each query by which retriever wins on AVERAGE over paraphrases.

    :param bm25/biencoder: retriever objects for the collection being
        labelled. Default to the MS MARCO indexes.
    :param n_variants: paraphrases per query; k = n_variants + 1
        measurements including the original.
    :param z: margin as a multiple of the standard error (see Z_MARGIN).
    :param variants_path: optional parquet cache for the generated
        paraphrases.

    For every variant of a query both systems are scored with nDCG@10, and
    the paired difference d_i = ndcg_semantic_i - ndcg_bm25_i is taken --
    paired because both systems see the same formulation, so the difference
    cancels how hard that particular wording is. The query is labelled only
    if |mean(d)| > z * SE, with SE = std(d) / sqrt(k): the winner has to
    survive reformulation, not just win once.

    Two consequences worth knowing:
      * a query whose variants disagree is dropped no matter how large the
        mean difference is, which is the point -- that is a coin flip, not
        a routing decision;
      * a query with a single usable variant has an undefined standard
        deviation and is dropped as well, since nothing can be said about
        its stability.

    THE ASSUMPTION: a paraphrase inherits the qrels of the query it came
    from, i.e. it is taken to express the same information need. That is
    also the method's main risk -- a paraphrase that drifts semantically
    scores 0 for both systems against the wrong judged passage, adding
    noise instead of averaging it away. `diff_std` is the column to watch:
    if it is systematically huge, the paraphraser is the suspect.
    """
    semantic_retriever = (biencoder or BiEncoderRetriever()).retriever(10)
    bm25_retriever = (bm25 or BM25Retriever()).retriever(10)

    cached = _load_or_build_variants(queries_df, n_variants, variants_path) \
        if variants_path else None

    parts = []
    for start in range(0, len(queries_df), chunk_size):
        chunk = queries_df.iloc[start:start + chunk_size]
        if cached is not None:
            chunk_variants = cached[cached["qid"].isin(set(chunk["qid"]))]
        else:
            chunk_variants = _build_variants(chunk, n_variants)

        variant_ids = chunk_variants["qid"].astype(str) + VARIANT_SEP + \
            chunk_variants["vid"].astype(str)
        topics = pd.DataFrame({"qid": variant_ids.to_numpy(),
                               "query": chunk_variants["query"].astype(str).to_numpy()})

        # Each variant is scored against the judgements of the query it was
        # generated from -- see THE ASSUMPTION above.
        chunk_qrels = chunk_variants[["qid", "vid"]].merge(qrels_df, on="qid")
        chunk_qrels = pd.DataFrame({
            "qid": chunk_qrels["qid"].astype(str) + VARIANT_SEP + chunk_qrels["vid"].astype(str),
            "docno": chunk_qrels["docno"].to_numpy(),
            "label": chunk_qrels["label"].to_numpy(),
        })

        results = pt.Experiment([semantic_retriever, bm25_retriever], topics, chunk_qrels,
                                eval_metrics=["ndcg_cut_10"],
                                names=["semantic", "bm25"], perquery=True)
        scores = results.pivot(index="qid", columns="name", values="value")
        # A system that returned nothing for a variant scored 0 there, not
        # NaN -- same convention evaluator.py applies before its paired tests.
        scores = scores.reindex(topics["qid"].to_numpy()).fillna(0.0)
        # reset_index: the pivot's index is itself called "qid", and groupby
        # refuses a name that is both an index level and a column.
        scores = scores.assign(
            qid=pd.Index(scores.index).str.rsplit(VARIANT_SEP, n=1).str[0].to_numpy(),
            d=scores["semantic"] - scores["bm25"]).reset_index(drop=True)

        parts.append(scores.groupby("qid").agg(
            ndcg_semantic=("semantic", "mean"),
            ndcg_bm25=("bm25", "mean"),
            delta=("d", "mean"),
            diff_std=("d", "std"),
            n_variants=("d", "size"),
            votes_semantic=("d", lambda col: int((col > 0).sum())),
        ).reset_index())
        print(f"  scored {min(start + chunk_size, len(queries_df))}/{len(queries_df)} queries",
              flush=True)

    aggregate = pd.concat(parts, ignore_index=True)

    # Positive delta = the dense retriever scores higher on average, i.e.
    # "semantic" wins. A NaN std (one usable variant) makes the comparison
    # False, so those queries drop out on their own.
    se = aggregate["diff_std"] / np.sqrt(aggregate["n_variants"])
    decided = aggregate[aggregate["delta"].abs() > z * se].copy()
    decided["label"] = np.where(decided["delta"] > 0, "semantic", "bm25")

    # Disjoint buckets, so the three numbers add up to `dropped`.
    dropped = len(aggregate) - len(decided)
    too_few = aggregate["diff_std"].isna()
    flat = (~too_few) & (aggregate["delta"] == 0)
    unstable = (~too_few) & (~flat) & (aggregate["delta"].abs() <= z * se)
    single, flat, unstable = int(too_few.sum()), int(flat.sum()), int(unstable.sum())
    print(f"  {len(aggregate)} evaluated, {dropped} dropped "
          f"({dropped / max(len(aggregate), 1):.1%}): {flat} with no difference at all, "
          f"{unstable} whose winner is within {z}x its own standard error, "
          f"{single} with too few usable variants")
    print(f"  mean variants per query {aggregate['n_variants'].mean():.2f}, "
          f"median dispersion of the paired difference {aggregate['diff_std'].median():.4f}")

    return queries_df.merge(
        decided[["qid", "label", "ndcg_bm25", "ndcg_semantic", "delta",
                 "diff_std", "n_variants", "votes_semantic"]],
        on="qid", how="inner")


# ---------------------------------------------------------------------------
# nDCG-based labelling (TREC DL'19 / DL'20)
# ---------------------------------------------------------------------------

def generate_labels(queries_df, qrels_df, epsilon=EPSILON_NDCG, bm25=None, biencoder=None):
    """:param bm25/biencoder: retriever objects for the collection being
    labelled. Default to the MS MARCO indexes.

    For deep, graded qrels only -- see the module docstring above for why
    this is the wrong instrument on MS MARCO train/dev."""
    semantic_retriever = (biencoder or BiEncoderRetriever()).retriever(10)
    bm25_retriever = (bm25 or BM25Retriever()).retriever(10)
    results_df = pt.Experiment([semantic_retriever, bm25_retriever], queries_df, qrels_df, eval_metrics=["ndcg_cut_10"], names=["semantic", "bm25"], perquery=True)
    aggregate = results_df.pivot(index="qid", columns="name", values="value").reset_index()
    # Renamed to avoid a float column called `bm25` sitting next to a
    # `label` column whose values are the string "bm25".
    aggregate = aggregate.rename(columns={"bm25": "ndcg_bm25", "semantic": "ndcg_semantic"})

    # Gap-based labelling with a SYMMETRIC margin: a system wins the label
    # only by beating the other by more than epsilon. Queries inside the
    # neutral band are not labelled at all and are dropped -- which is what
    # "the threshold avoids labeling near-ties" actually requires. An
    # asymmetric rule ("X otherwise") would instead dump every ambiguous
    # case into one class, inflating it.
    gap = aggregate["ndcg_bm25"] - aggregate["ndcg_semantic"]
    decided = aggregate[gap.abs() > epsilon].copy()
    decided["label"] = (decided["ndcg_bm25"] > decided["ndcg_semantic"]).map({
        True: "bm25",
        False: "semantic"
    })

    dropped = len(aggregate) - len(decided)
    both_zero = int(((aggregate["ndcg_bm25"] == 0) & (aggregate["ndcg_semantic"] == 0)).sum())
    print(f"  {len(aggregate)} evaluated, {dropped} dropped as near-ties "
          f"({dropped / max(len(aggregate), 1):.1%}), of which {both_zero} scored 0-0")

    # inner join: near-tie queries leave the dataset entirely.
    return queries_df.merge(decided[["qid", "label", "ndcg_bm25", "ndcg_semantic"]],
                            on="qid", how="inner")


MSMARCO_DIR = Path("/data/collections/MSMARCO/passage")

# name -> (queries file, qrels file, qrels separator, output parquet, mode)
#
# Three disjoint splits with distinct roles:
#   train  -> fits the routers
#   dev    -> model selection (neural router's load_best_model_at_end)
#   dl19   -> the set results are REPORTED on. TREC Deep Learning 2019 has
#             deep, graded judgements, unlike MS MARCO train/dev whose qrels
#             are sparse and binary (~1 judged passage per query). Only 43
#             of its 200 topics are judged; the valid_qids filter below
#             reduces to those automatically. Its qrels are TREC-format,
#             i.e. SPACE separated.
#
# The mode is the labelling function: "rank" for the sparse binary splits,
# "ndcg" where the judgements are deep enough for nDCG@10 to mean
# something. Note this makes train and test labels two different
# functions -- worth stating whenever routing accuracy/F1 is compared
# across them, since the evaluation itself (evaluator.py) is unaffected.
SPLITS = {
    "train": ("queries.train.tsv", "qrels.train.tsv", "\t", "./labeled_queries.parquet", "rank"),
    "dev": ("queries.dev.tsv", "qrels.dev.tsv", "\t", "./labeled_queries_dev.parquet", "rank"),
    "dl19": ("msmarco-test2019-queries.tsv.gz", "2019qrels-pass.txt", r"\s+",
             "./labeled_queries_dl19.parquet", "ndcg"),
}

# Splits fetched through ir_datasets rather than from the shared disk.
# dl20 is the natural companion to dl19: same corpus (MS MARCO passage v1),
# same NIST deep-pooled graded judgements, 54 judged topics against dl19's
# 43. Together they roughly double the evaluation material.
# NOTE there is no dl21+: TREC DL 2021 onwards moved to MS MARCO **v2**,
# a different collection (~138M passages, incompatible docnos), so its
# qrels point at documents this index doesn't contain.
IRDS_SPLITS = {
    "dl20": ("irds:msmarco-passage/trec-dl-2020", "./labeled_queries_dl20.parquet", "ndcg"),
}


def _label_and_save(queries_df, qrels_df, out_path, mode, sample=0, seed=42, **kwargs):
    valid_qids = set(qrels_df["qid"].unique())
    queries_df = queries_df[queries_df["qid"].isin(valid_qids)]
    if sample and sample < len(queries_df):
        queries_df = queries_df.sample(n=sample, random_state=seed)
        print(f"{out_path}: {len(queries_df)} judged queries (random sample, seed {seed})")
    else:
        print(f"{out_path}: {len(queries_df)} judged queries")

    if mode == "rank":
        labeled_queries = generate_labels_by_rank(queries_df, qrels_df, **kwargs)
    elif mode == "variants":
        labeled_queries = generate_labels_by_variants(queries_df, qrels_df, **kwargs)
    elif mode == "ndcg":
        labeled_queries = generate_labels(queries_df, qrels_df, **kwargs)
    else:
        raise ValueError(f"Unknown labelling mode {mode!r}, choose one of {MODES}")

    labeled_queries.to_parquet(out_path, index=False)
    print(f"  kept {len(labeled_queries)} labelled queries")
    print(labeled_queries["label"].value_counts().to_string())
    return labeled_queries


def build_split(queries_file, qrels_file, qrels_sep, out_path, mode, **kwargs):
    return _label_and_save(load_msmarco_queries(MSMARCO_DIR / queries_file),
                           load_msmarco_qrels(MSMARCO_DIR / qrels_file, sep=qrels_sep),
                           out_path, mode, **kwargs)


def build_irds_split(dataset_id, out_path, mode, **kwargs):
    ds = pt.get_dataset(dataset_id)
    return _label_and_save(ds.get_topics(), ds.get_qrels(), out_path, mode, **kwargs)


def main():
    parser = argparse.ArgumentParser(
        description="Generate the routing labels for one or more splits, "
                    "e.g. python data/label_generator.py dl19 dl20")
    parser.add_argument("splits", nargs="*", default=None,
                        help=f"which splits to build; default: all of "
                             f"{list(SPLITS) + list(IRDS_SPLITS)}")
    parser.add_argument("--mode", choices=MODES, default=None,
                        help="override the labelling function the split would use "
                             "by default (rank for train/dev, ndcg for dl19/dl20). "
                             "'variants' averages nDCG@10 over paraphrases of each "
                             "query and keeps only the queries whose winner survives "
                             "reformulation")
    parser.add_argument("--out", default=None,
                        help="override the output parquet path. Only valid for a "
                             "single split -- useful for writing an alternative "
                             "labelling next to the current one instead of over it")
    parser.add_argument("--sample", type=int, default=0,
                        help="label only N randomly drawn queries per split (0 = all). "
                             "Retrieving to depth 1000 over the whole training set is "
                             "expensive; a sample is enough to check the label "
                             "distribution before committing to a full run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depth", type=int, default=RANK_DEPTH,
                        help="retrieval depth for the rank-based labels")
    parser.add_argument("--epsilon", type=float, default=None,
                        help="labelling margin for the rank and ndcg modes. Log-rank "
                             f"units for rank (default {EPSILON_LOGRANK:.3f} = log 2), "
                             f"nDCG for ndcg (default {EPSILON_NDCG}). The variants "
                             "mode has no fixed margin -- see --z")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE,
                        help="queries per retrieval batch")
    parser.add_argument("--variants", type=int, default=N_VARIANTS,
                        help="paraphrases generated per query in variants mode; the "
                             "original query is always measured too")
    parser.add_argument("--z", type=float, default=Z_MARGIN,
                        help="variants mode: label a query only if the mean paired "
                             "difference exceeds this many standard errors")
    parser.add_argument("--variant-chunk-size", type=int, default=VARIANT_CHUNK_SIZE,
                        help="queries per batch in variants mode (each becomes k topics)")
    parser.add_argument("--variants-cache", default=None,
                        help="parquet path for the generated paraphrases. Written on "
                             "the first run and reused afterwards, which matters "
                             "because paraphrasing a full split is hours of GPU time")
    args = parser.parse_args()

    names = args.splits or list(SPLITS) + list(IRDS_SPLITS)
    if args.out and len(names) > 1:
        parser.error("--out names a single file, so it cannot be combined with "
                     f"several splits (got {names})")

    for name in names:
        print(f"\n=== {name} ===")
        if name in SPLITS:
            *split, out_path, mode = SPLITS[name]
        elif name in IRDS_SPLITS:
            *split, out_path, mode = IRDS_SPLITS[name]
        else:
            raise ValueError(f"Unknown split {name!r}; "
                             f"available: {list(SPLITS) + list(IRDS_SPLITS)}")

        mode = args.mode or mode
        out_path = args.out or out_path
        print(f"labelling mode: {mode}")

        kwargs = {}
        if mode == "rank":
            kwargs["depth"] = args.depth
            kwargs["chunk_size"] = args.chunk_size
            if args.epsilon is not None:
                kwargs["epsilon"] = args.epsilon
        elif mode == "ndcg":
            if args.epsilon is not None:
                kwargs["epsilon"] = args.epsilon
        elif mode == "variants":
            kwargs["n_variants"] = args.variants
            kwargs["z"] = args.z
            kwargs["chunk_size"] = args.variant_chunk_size
            kwargs["variants_path"] = args.variants_cache
            if args.epsilon is not None:
                parser.error("--epsilon does not apply to the variants mode; its "
                             "margin is --z, in units of the measured standard error")

        builder = build_split if name in SPLITS else build_irds_split
        builder(*split, out_path, mode, sample=args.sample, seed=args.seed, **kwargs)


if __name__ == "__main__":
    main()
