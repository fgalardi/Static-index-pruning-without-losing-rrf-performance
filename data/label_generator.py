import pyterrier as pt
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.biencoder_retriever import BiEncoderRetriever
from retrieval.bm25_retriever import BM25Retriever
from data.dataset_loader import (load_msmarco_queries, load_msmarco_qrels,
                                 load_nfcorpus_split)
from pathlib import Path


def generate_labels(queries_df, qrels_df, epsilon, bm25=None, biencoder=None):
    """:param bm25/biencoder: retriever objects for the collection being
    labelled. Default to the MS MARCO indexes."""
    semantic_retriever = (biencoder or BiEncoderRetriever()).retriever(10)
    bm25_retriever = (bm25 or BM25Retriever()).retriever(10)
    results_df = pt.Experiment([semantic_retriever, bm25_retriever], queries_df, qrels_df, eval_metrics=["ndcg_cut_10"], names=["semantic", "bm25"], perquery=True)
    aggregate = results_df.pivot(index="qid", columns="name", values="value").reset_index()
    # Renamed to avoid a float column called `bm25` sitting next to a
    # `label` column whose values are the string "bm25".
    aggregate = aggregate.rename(columns={"bm25": "ndcg_bm25", "semantic": "ndcg_semantic"})

    # Strategy A (gap-based labelling) with a SYMMETRIC margin: a system
    # wins the label only by beating the other by more than epsilon.
    # Queries inside the neutral band are not labelled at all and are
    # dropped -- which is what "the threshold avoids labeling near-ties"
    # actually requires. An asymmetric rule ("X otherwise") would instead
    # dump every ambiguous case into one class, inflating it.
    #
    # This also disposes of the queries where both systems score 0, i.e.
    # neither retrieved the (usually single) judged relevant passage in its
    # top 10: their gap is 0, so they fall in the band. Those carry no
    # routing signal -- whichever system you pick, the outcome is identical
    # -- so training on them would just be fitting noise.
    gap = aggregate["ndcg_bm25"] - aggregate["ndcg_semantic"]
    decided = aggregate[gap.abs() > epsilon].copy()
    decided["label"] = (decided["ndcg_bm25"] >= decided["ndcg_semantic"]).map({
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
EPSILON = 0.005

# name -> (queries file, qrels file, qrels separator, output parquet)
#
# Three disjoint splits with distinct roles:
#   train  -> fits the routers
#   dev    -> model selection (neural router's load_best_model_at_end)
#   dl19   -> the set results are REPORTED on. TREC Deep Learning 2019 has
#             deep, graded judgements, unlike MS MARCO train/dev whose qrels
#             are sparse and binary (~1 judged passage per query), which
#             makes their nDCG@10 -- and therefore the labels derived from
#             it -- much coarser. Only 43 of its 200 topics are judged; the
#             valid_qids filter below reduces to those automatically.
#             Its qrels are TREC-format, i.e. SPACE separated.
#
# The msmarco- prefix is deliberate: NFCorpus has splits called train and
# dev too, and an unprefixed name would silently resolve to whichever dict
# main() happens to check first.
SPLITS = {
    "msmarco-train": ("queries.train.tsv", "qrels.train.tsv", "\t",
                      "./labeled_queries_msmarco.parquet"),
    "msmarco-dev": ("queries.dev.tsv", "qrels.dev.tsv", "\t",
                    "./labeled_queries_msmarco_dev.parquet"),
    "dl19": ("msmarco-test2019-queries.tsv.gz", "2019qrels-pass.txt", r"\s+",
             "./labeled_queries_dl19.parquet"),
}

# Splits fetched through ir_datasets rather than from the shared disk.
# dl20 is the natural companion to dl19: same corpus (MS MARCO passage v1),
# same NIST deep-pooled graded judgements, 54 judged topics against dl19's
# 43. Together they roughly double the evaluation material.
# NOTE there is no dl21+: TREC DL 2021 onwards moved to MS MARCO **v2**,
# a different collection (~138M passages, incompatible docnos), so its
# qrels point at documents this index doesn't contain.
IRDS_SPLITS = {
    "dl20": ("irds:msmarco-passage/trec-dl-2020", "./labeled_queries_dl20.parquet"),
}

# NFCorpus: the collection the thesis works on now, and the default here.
#
# The three splits share ONE corpus and therefore one pair of indexes, so
# unlike the MS MARCO splits there is nothing collection-specific to pass
# to generate_labels -- the default retrievers already point at the right
# indexes.
#
# The output names are the ones the routers read by default
# (neural_routing.py reads ./labeled_queries.parquet, and --dev defaults to
# ./labeled_queries_dev.parquet), so nothing downstream needs changing.
NFCORPUS_SPLITS = {
    "train": "./labeled_queries.parquet",
    "dev": "./labeled_queries_dev.parquet",
    "test": "./labeled_queries_test.parquet",
}


def _label_and_save(queries_df, qrels_df, out_path, epsilon=EPSILON):
    valid_qids = set(qrels_df["qid"].unique())
    queries_df = queries_df[queries_df["qid"].isin(valid_qids)]
    print(f"{out_path}: {len(queries_df)} judged queries")

    labeled_queries = generate_labels(queries_df, qrels_df, epsilon)
    labeled_queries.to_parquet(out_path, index=False)
    print(f"  kept {len(labeled_queries)} labelled queries")
    print(labeled_queries["label"].value_counts().to_string())
    return labeled_queries


def build_split(queries_file, qrels_file, qrels_sep, out_path, epsilon=EPSILON):
    return _label_and_save(load_msmarco_queries(MSMARCO_DIR / queries_file),
                           load_msmarco_qrels(MSMARCO_DIR / qrels_file, sep=qrels_sep),
                           out_path, epsilon)


def build_irds_split(dataset_id, out_path, epsilon=EPSILON):
    ds = pt.get_dataset(dataset_id)
    return _label_and_save(ds.get_topics(), ds.get_qrels(), out_path, epsilon)


def build_nfcorpus_split(split, out_path, epsilon=EPSILON):
    topics_df, qrels_df = load_nfcorpus_split(split)
    return _label_and_save(topics_df, qrels_df, out_path, epsilon)


def main():
    # Optionally restrict to some splits:
    #   python -m data.label_generator train
    #   python -m data.label_generator dl19 dl20
    names = sys.argv[1:] or list(NFCORPUS_SPLITS)
    known = list(NFCORPUS_SPLITS) + list(SPLITS) + list(IRDS_SPLITS)
    for name in names:
        print(f"\n=== {name} ===")
        if name in NFCORPUS_SPLITS:
            build_nfcorpus_split(name, NFCORPUS_SPLITS[name])
        elif name in SPLITS:
            build_split(*SPLITS[name])
        elif name in IRDS_SPLITS:
            build_irds_split(*IRDS_SPLITS[name])
        else:
            raise ValueError(f"Unknown split {name!r}; available: {known}")


if __name__ == "__main__":
    main()

