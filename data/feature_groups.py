"""
Lightweight, dependency-free definitions shared by the feature router, the
ablation study and the evaluator.

Deliberately kept in its own module (instead of living in
data/feature_extractor.py) because importing feature_extractor loads spacy,
GPT-2, the T5 paraphraser, the sentence-transformer AND opens the BM25
index at module level. Anything that only needs the column names/label
mapping shouldn't pay that cost.
"""
import pandas as pd

# Columns that are identifiers/targets, never model features.
# Every labelling mode in label_generator writes the per-query quantities
# it derived the label from -- rank_bm25 / rank_semantic / delta for the
# rank mode, ndcg_bm25 / ndcg_semantic for the pooled one, plus diff_std /
# n_variants / votes_semantic for the variant mode. They all come from the
# qrels, so feeding any of them to a model would be straight target
# leakage. Listed here as a guard -- they are not part of features.parquet
# today.
NON_FEATURE_COLUMNS = ["qid", "query", "label",
                       "rank_bm25", "rank_semantic", "delta",
                       "ndcg_bm25", "ndcg_semantic",
                       "diff_std", "n_variants", "votes_semantic"]

# Same convention as routing/neural_routing.py, so both routers agree.
LABEL2ID = {"bm25": 0, "semantic": 1}
ID2LABEL = {0: "bm25", 1: "semantic"}

# Feature groups for evaluation/ablation.py (leave-one-group-out study).
FEATURE_GROUPS = {
    "post_retrieval": ["score_gap", "score_variance", "clarity", "nqc", "prf_idf"],
    "lexical": ["query_length", "avg_idf", "max_idf", "min_idf", "idf_variance", "vocabulary_richness"],
    "syntactic": ["pos_NOUN", "pos_VERB", "pos_ADJ", "pos_ADV", "pos_PROPN", "pos_NUM",
                  "ent_PERSON", "ent_ORG", "ent_GPE", "ent_DATE", "ent_MONEY",
                  "noun_phrase_density"],
    "semantic": ["embedding_norm", "embedding_variance", "semantic_density"],
    "structural": ["boolean_operators", "quotes", "numeric_terms", "question_types"],
    "lm_based": ["perplexity", "token_distribution_entropy"],
}


def encode_labels(labels: pd.Series) -> pd.Series:
    """
    label_generator.py writes labels as strings ("bm25"/"semantic"), but
    XGBoost needs numeric classes. Passes already-numeric labels through
    unchanged, so this is safe to call twice.
    """
    if pd.api.types.is_numeric_dtype(labels):
        return labels.astype(int)
    return labels.map(LABEL2ID)


def feature_columns(df: pd.DataFrame) -> list:
    """The model-input columns of a features dataframe, in dataframe order."""
    return [c for c in df.columns if c not in NON_FEATURE_COLUMNS]
