import spacy
import numpy
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM, pipeline
from sentence_transformers import SentenceTransformer
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.bm25_retriever import BM25Retriever
from retrieval.qpptk_index_adapter import compute_post_retrieval_qpp_features
# Column names / feature groups live in the lightweight data.feature_groups
# module so that ablation.py & feature_router.py can import them without
# loading spacy/GPT-2/T5/the BM25 index. Re-exported here for convenience.
from data.feature_groups import FEATURE_GROUPS, NON_FEATURE_COLUMNS
from collections import Counter
import pandas as pd
import math




#spacy pipeline for syntactic features
nlp_syntactic = spacy.load("en_core_web_sm")
#sentence paraphrase model
paraphrase_pipeline = pipeline("text2text-generation", model="./t5_paraphrase", tokenizer="./t5_paraphrase")#se voglio usare la pipeline
#embedding model
embedding_model = SentenceTransformer("./all-MiniLM-L6-v2")
#language model
tokenizer_lm = AutoTokenizer.from_pretrained("./gpt2")
lm = AutoModelForCausalLM.from_pretrained("./gpt2")
class BM25Context:
    """
    Everything in feature extraction that depends on the *collection*.

    The NLP models above (spacy, T5, SBERT, GPT-2) are collection-independent
    and stay module-level, so they're loaded once and reused across all
    collections. Only the BM25 index and retriever change per collection,
    which is what makes the zero-shot BEIR runs possible without reloading
    several GB of models per dataset.
    """

    def __init__(self, index_path=None, num_results=10):
        self.bm25 = BM25Retriever(index_path)
        self.index_path = self.bm25.index_path
        self.index = self.bm25.index()
        self.retriever = self.bm25.retriever(num_results)


def post_retrieval_features(qid, query, ctx):
    results = ctx.retriever.search(query)
    scores = results["score"].astype(float).values

    # Clarity, NQC and PRF-IDF computed via qpptk's reference implementation
    # (see retrieval/qpptk_index_adapter.py), operating on the same BM25
    # index/results without modifying the original index. All three treat
    # the retrieved docs as pseudo-relevant (standard PRF assumption).
    qpp_scores = compute_post_retrieval_qpp_features(qid, query, results, ctx.index_path)

    return {
        "score_gap": scores[0] - scores[1] if len(scores) > 1 else 0,
        "score_variance": scores.var() if len(scores) > 0 else 0,
        "clarity": qpp_scores["clarity"],
        "nqc": qpp_scores["nqc"],
        "prf_idf": qpp_scores["prf_idf"],
    }


def get_idf_term(term, ctx):
    df = ctx.index.getLexicon()[term].getDocumentFrequency()
    N = ctx.index.getCollectionStatistics().getNumberOfDocuments()
    return math.log((N + 1) / (df + 1))

def idf_features(doc, ctx):
    terms = [t.text.lower() for t in doc if t.is_alpha and not t.is_stop]


    idfs = numpy.array([get_idf_term(t, ctx) for t in terms])

    return {
        "avg_idf": float(idfs.mean()),
        "max_idf": float(idfs.max()),
        "min_idf": float(idfs.min()),
        "idf_variance": float(idfs.var())
    }

def noun_phrase_density(doc):
    noun_phrase_tokens = sum(len(chunk) for chunk in doc.noun_chunks)
    return noun_phrase_tokens / len(doc)


def semantic_density(doc):
    content_pos = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
    return sum(1 for token in doc if token.pos_ in content_pos) / len(doc)

def token_distribution_entropy(doc):
    tokens = [token.text.lower() for token in doc if token.is_alpha]

    counts = Counter(tokens)
    total = len(tokens)

    return -sum((c / total) * math.log(c / total) for c in counts.values())


def paraphrase(sentence):
    text = "paraphrase: " + sentence + " </s>"

    outputs = paraphrase_pipeline(
        text,
        max_length=256,
        do_sample=True,
        top_k=120,
        top_p=0.95,
        num_return_sequences=5
    )

    paraphrases = [out["generated_text"] for out in outputs]
    return paraphrases

def process_query(query):
    return nlp_syntactic(query)

def query_embedding_norm(query):
    query_embedding = embedding_model.encode(query)
    norm = numpy.linalg.norm(query_embedding)
    return norm

def query_embedding_variance(paraphrases):
    embeddings = embedding_model.encode(paraphrases)
    centroid = embeddings.mean(axis=0)

    distances = numpy.linalg.norm(embeddings - centroid, axis=1)
    return distances.var()

def query_length(doc):
    return len(doc)

def query_pos_tags(doc):
    pos_tags = [token.pos_ for token in doc]
    return pos_tags

def named_entity_recognition(doc):
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    return entities

def numeric_terms(doc):
    return any(token.like_num for token in doc)

def quotes(doc):
    return any(token.is_quote for token in doc)

def question_types(doc):
    return any(token.tag_ in ["WP", "WRB"] for token in doc)

def boolean_operators(doc):
    return any(token.text.lower() in ["and", "or", "not"] for token in doc)

def perplexity(query):
    inputs = tokenizer_lm(query, return_tensors="pt")
    with torch.no_grad():
        outputs = lm(**inputs, labels=inputs["input_ids"])
        ppl = torch.exp(outputs.loss)
    return ppl.item()

def vocabulary_richness(query):
    doc = nlp_syntactic(query)

    tokens = [token.text.lower() for token in doc if token.is_alpha]

    if len(tokens) == 0:
        return 0

    return len(set(tokens)) / len(tokens)

def entity_features(doc):
    counts = Counter(ent.label_ for ent in doc.ents)
    return {
        "ent_PERSON": counts.get("PERSON", 0)/len(doc.ents) if len(doc.ents) > 0 else 0,
        "ent_ORG": counts.get("ORG", 0)/len(doc.ents) if len(doc.ents) > 0 else 0,
        "ent_GPE": counts.get("GPE", 0)/len(doc.ents) if len(doc.ents) > 0 else 0,
        "ent_DATE": counts.get("DATE", 0)/len(doc.ents) if len(doc.ents) > 0 else 0,
        "ent_MONEY": counts.get("MONEY", 0)/len(doc.ents) if len(doc.ents) > 0 else 0
    }

def pos_tag_features(doc):
    counts = Counter(token.pos_ for token in doc)
    return {
        "pos_NOUN": counts.get("NOUN", 0)/len(doc) if len(doc) > 0 else 0,
        "pos_VERB": counts.get("VERB", 0)/len(doc) if len(doc) > 0 else 0,
        "pos_ADJ": counts.get("ADJ", 0)/len(doc) if len(doc) > 0 else 0,
        "pos_ADV": counts.get("ADV", 0)/len(doc) if len(doc) > 0 else 0,
        "pos_PROPN": counts.get("PROPN", 0)/len(doc) if len(doc) > 0 else 0,
        "pos_NUM": counts.get("NUM", 0)/len(doc) if len(doc) > 0 else 0
    }


def features(queries_df, ctx=None):
    """:param ctx: BM25Context for the collection these queries belong to.
    Defaults to the MS MARCO index."""
    ctx = ctx or BM25Context()
    rows = []

    for _, row in queries_df.iterrows():
        qid = row["qid"]
        query = row["query"]
        label = row["label"]

        doc = process_query(query)
        paraphrases = paraphrase(query)

        feat = {
            "qid": qid,
            "query": query,
            "query_length": query_length(doc),
            "numeric_terms": numeric_terms(doc),
            "quotes": quotes(doc),
            "question_types": question_types(doc),
            "boolean_operators": boolean_operators(doc),
            "perplexity": perplexity(query),
            "vocabulary_richness": vocabulary_richness(query),
            "embedding_norm": query_embedding_norm(query),
            "embedding_variance": query_embedding_variance(paraphrases),
            "noun_phrase_density": noun_phrase_density(doc),
            "semantic_density": semantic_density(doc),
            "token_distribution_entropy": token_distribution_entropy(doc),
            "label": label
            }

        feat.update(pos_tag_features(doc))
        feat.update(entity_features(doc))
        feat.update(idf_features(doc, ctx))
        feat.update(post_retrieval_features(qid, query, ctx))

        rows.append(feat)

    return pd.DataFrame(rows)


def main():
    queries_df = pd.read_parquet("./labeled_queries.parquet")
    features_df = features(queries_df)
    features_df.to_parquet("./features.parquet")

if __name__ == "__main__":
    main()