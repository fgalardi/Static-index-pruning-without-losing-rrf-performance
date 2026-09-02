"""
Lightweight, dependency-free definitions shared by the feature router, the
ablation study and the evaluator.

Deliberately kept in its own module (instead of living in
data/feature_extractor.py) because importing feature_extractor loads spacy,
GPT-2, the T5 paraphraser, the sentence-transformer AND opens the BM25
index at module level. Anything that only needs the column names/label
mapping shouldn't pay that cost.
"""
import numpy as np
import pandas as pd

# Columns that are identifiers/targets, never model features.
# ndcg_bm25 / ndcg_semantic are the per-query values label_generator derives
# the label from: they come from the qrels, so feeding them to a model would
# be straight target leakage. Listed here as a guard -- they are not part of
# features.parquet today.
NON_FEATURE_COLUMNS = ["qid", "query", "label", "ndcg_bm25", "ndcg_semantic"]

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


TARGET_MODES = ("hard", "soft")

# Temperature of the sigmoid used for soft targets. The nDCG gap spans
# roughly [-1, 1]; with tau=0.1 a gap of 0.2 maps to 0.88, one of 0.05 to
# 0.62, and a tie to 0.5. It plays the role epsilon plays for hard labels,
# except it attenuates near-ties instead of discarding them.
SOFT_TAU = 0.1


def build_target(df: pd.DataFrame, mode: str = "hard", tau: float = SOFT_TAU):
    """
    The learning target, in whichever formulation is being used. Both
    routers call this, so the definition of "what we are learning" lives in
    exactly one place and cannot drift between them.

    "hard": the 0/1 class from the `label` column, i.e. which retriever won
        by more than epsilon. A query where the dense retriever wins by 0.5
        and one where it wins by 0.06 are the same example.

    "soft": sigmoid of the nDCG gap, in [0, 1], oriented like LABEL2ID so
        that 1 means "semantic". Keeps the *magnitude* of the advantage, so
        the loss naturally cares most about the queries where routing wrong
        costs the most -- which is what actually matters, since the goal is
        nDCG and not classification accuracy.
    """
    if mode == "hard":
        return encode_labels(df["label"])
    if mode == "soft":
        gap = df["ndcg_semantic"] - df["ndcg_bm25"]
        return 1.0 / (1.0 + np.exp(-gap / tau))
    raise ValueError(f"Unknown target mode {mode!r}, choose one of {TARGET_MODES}")
