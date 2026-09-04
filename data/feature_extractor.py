import argparse
import spacy
import numpy
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.bm25_retriever import BM25Retriever
from retrieval.qpptk_index_adapter import compute_post_retrieval_qpp_features, get_query_tokenizer
# Column names / feature groups live in the lightweight data.feature_groups
# module so that ablation.py & feature_router.py can import them without
# loading spacy/GPT-2/T5/the BM25 index. Re-exported here for convenience.
from data.feature_groups import FEATURE_GROUPS, NON_FEATURE_COLUMNS
from collections import Counter
import pandas as pd
import math

# Queries processed per batch through the generative/encoder models. Lower
# it if the GPU runs out of memory (the T5 paraphraser is the hungriest,
# since it emits N_PARAPHRASES sequences per query).
BATCH_SIZE = 128
N_PARAPHRASES = 5

# Without this the generative models stay on the CPU, which is the single
# biggest cause of slow feature extraction on a GPU machine.
TORCH_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

#spacy pipeline for syntactic features
nlp_syntactic = spacy.load("en_core_web_sm")
# Sentence paraphrase model. Used through the model directly rather than
# transformers' pipeline(): recent versions dropped the
# "text2text-generation" task, and calling generate() ourselves also
# batches better and avoids the pipeline's per-call overhead.
paraphrase_tokenizer = AutoTokenizer.from_pretrained("./t5_paraphrase")
paraphrase_model = AutoModelForSeq2SeqLM.from_pretrained(
    "./t5_paraphrase").to(TORCH_DEVICE).eval()
#embedding model
embedding_model = SentenceTransformer("./all-MiniLM-L6-v2")
#language model
tokenizer_lm = AutoTokenizer.from_pretrained("./gpt2")
# GPT-2 has no pad token; batching needs one, and the pad positions are
# masked out of the loss below so this does not affect the perplexities.
if tokenizer_lm.pad_token is None:
    tokenizer_lm.pad_token = tokenizer_lm.eos_token
lm = AutoModelForCausalLM.from_pretrained("./gpt2").to(TORCH_DEVICE).eval()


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
        # Cached because each of these is a JVM call, and get_idf_term runs
        # once per query term.
        self.lexicon = self.index.getLexicon()
        self.num_docs = self.index.getCollectionStatistics().getNumberOfDocuments()
        self._tokenizer = get_query_tokenizer(self.index_path)

    def stem(self, term):
        """The index's own stemmer, so lexicon lookups actually match."""
        return self._tokenizer.stem(term)

    def tokenize(self, text):
        """The query as index-matching terms: Terrier's tokeniser plus the
        index's stemmer. The same segmentation the documents received."""
        return self._tokenizer.tokens(text)


# --------------------------------------------------------------------------
# Batched versions of the expensive steps.
#
# The originals ran one query at a time, which on a training set of hundreds
# of thousands of queries means the GPU sits idle between single-item
# forward passes. Each function below takes a list of queries and returns a
# list of results in the same order.
# --------------------------------------------------------------------------

def paraphrase_batch(sentences, n=N_PARAPHRASES):
    """:return: list (one entry per input) of lists of n paraphrases."""
    prompts = ["paraphrase: " + str(s) + " </s>" for s in sentences]
    enc = paraphrase_tokenizer(prompts, return_tensors="pt", padding=True,
                               truncation=True, max_length=256)
    enc = {k: v.to(TORCH_DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        out = paraphrase_model.generate(**enc,
                                        max_length=256,
                                        do_sample=True,
                                        top_k=120,
                                        top_p=0.95,
                                        num_return_sequences=n)
    # generate() returns batch_size * n sequences, grouped by input: the
    # first n belong to sentences[0], the next n to sentences[1], and so on.
    texts = paraphrase_tokenizer.batch_decode(out, skip_special_tokens=True)
    return [texts[i * n:(i + 1) * n] for i in range(len(prompts))]


def perplexity_batch(queries):
    """
    GPT-2 perplexity per query, computed in one padded forward pass.
    Pad positions are excluded from the loss, so results match the
    one-at-a-time computation.
    """
    enc = tokenizer_lm([str(q) for q in queries], return_tensors="pt",
                       padding=True, truncation=True, max_length=512)
    enc = {k: v.to(TORCH_DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        logits = lm(**enc).logits

    # Next-token prediction: align logits[t] with labels[t+1].
    shift_logits = logits[:, :-1, :]
    shift_labels = enc["input_ids"][:, 1:]
    shift_mask = enc["attention_mask"][:, 1:].float()

    loss = torch.nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        reduction="none").view(shift_labels.shape)

    token_counts = shift_mask.sum(dim=1).clamp(min=1)
    mean_loss = (loss * shift_mask).sum(dim=1) / token_counts
    return torch.exp(mean_loss).cpu().tolist()


def embedding_norm_batch(queries):
    emb = embedding_model.encode([str(q) for q in queries], batch_size=BATCH_SIZE)
    return numpy.linalg.norm(emb, axis=1).tolist()


def embedding_variance_batch(paraphrase_lists):
    """Variance of the distances to the centroid, per paraphrase group.
    All groups are encoded in a single flattened call, then split back."""
    flat = [p for group in paraphrase_lists for p in group]
    if not flat:
        return [0.0] * len(paraphrase_lists)
    emb = embedding_model.encode(flat, batch_size=BATCH_SIZE)

    variances, offset = [], 0
    for group in paraphrase_lists:
        group_emb = emb[offset:offset + len(group)]
        offset += len(group)
        if len(group_emb) == 0:
            variances.append(0.0)
            continue
        centroid = group_emb.mean(axis=0)
        variances.append(float(numpy.linalg.norm(group_emb - centroid, axis=1).var()))
    return variances


def post_retrieval_features_batch(qids, queries, ctx):
    """
    One BM25 retrieval call for the whole batch instead of one per query;
    Clarity/NQC/PRF-IDF still run per query (qpptk is inherently per-query),
    but on results that are already in memory.
    """
    topics = pd.DataFrame({"qid": [str(q) for q in qids], "query": [str(q) for q in queries]})
    all_results = ctx.retriever(topics)
    by_qid = dict(tuple(all_results.groupby("qid"))) if len(all_results) else {}

    rows = []
    for qid, query in zip(topics["qid"], topics["query"]):
        results = by_qid.get(qid)
        if results is None or len(results) == 0:
            rows.append({"score_gap": 0, "score_variance": 0,
                         "clarity": None, "nqc": None, "prf_idf": None})
            continue

        results = results.sort_values("rank")
        scores = results["score"].astype(float).values
        # Clarity, NQC and PRF-IDF via qpptk's reference implementation
        # (see retrieval/qpptk_index_adapter.py), on the same BM25
        # index/results without modifying the original index. All three
        # treat the retrieved docs as pseudo-relevant (standard PRF).
        qpp_scores = compute_post_retrieval_qpp_features(qid, query, results, ctx.index_path)
        rows.append({
            "score_gap": scores[0] - scores[1] if len(scores) > 1 else 0,
            "score_variance": scores.var() if len(scores) > 0 else 0,
            "clarity": qpp_scores["clarity"],
            "nqc": qpp_scores["nqc"],
            "prf_idf": qpp_scores["prf_idf"],
        })
    return rows


# --------------------------------------------------------------------------
# Per-document features: cheap, computed from an already-parsed spaCy doc.
# --------------------------------------------------------------------------

def get_idf_term(term, ctx):
    """
    IDF of an already-stemmed term, from the Terrier lexicon.

    :return: None if the term is not in the lexicon. That covers two cases,
        both of which the index itself ignores: Terrier stopwords, dropped
        at indexing time, and terms genuinely absent from the corpus.
    """
    try:
        df = ctx.lexicon[term].getDocumentFrequency()
    except KeyError:
        return None
    return math.log((ctx.num_docs + 1) / (df + 1))


def idf_features(query, ctx):
    """
    IDF statistics over the query terms *as the index sees them*: tokenised
    with Terrier's tokeniser and stemmed with the index's stemmer, then
    restricted to terms actually present in the lexicon.

    Takes the raw query string rather than the spaCy doc on purpose. spaCy
    is a linguistic tokeniser -- it splits contractions ("don't" -> "do" +
    "n't"), keeps non-ASCII letters, and uses its own stopword list -- so
    it produces forms the indexer would never have stored, which then look
    like unseen terms. Using the index's own pipeline makes queries and
    documents agree by construction.

    Terms missing from the lexicon are dropped rather than assigned a
    fabricated maximum IDF: they contribute nothing to BM25 either, and
    counting them would inflate avg/max in the wrong direction (a Terrier
    stopword is very common, not very rare).
    """
    idfs = [idf for idf in (get_idf_term(t, ctx) for t in ctx.tokenize(query))
            if idf is not None]
    if not idfs:
        return {"avg_idf": 0.0, "max_idf": 0.0, "min_idf": 0.0, "idf_variance": 0.0}

    idfs = numpy.array(idfs)
    return {
        "avg_idf": float(idfs.mean()),
        "max_idf": float(idfs.max()),
        "min_idf": float(idfs.min()),
        "idf_variance": float(idfs.var())
    }

def noun_phrase_density(doc):
    noun_phrase_tokens = sum(len(chunk) for chunk in doc.noun_chunks)
    return noun_phrase_tokens / len(doc) if len(doc) else 0


def semantic_density(doc):
    content_pos = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
    return sum(1 for token in doc if token.pos_ in content_pos) / len(doc) if len(doc) else 0

def token_distribution_entropy(doc):
    tokens = [token.text.lower() for token in doc if token.is_alpha]
    if not tokens:
        return 0

    counts = Counter(tokens)
    total = len(tokens)

    return -sum((c / total) * math.log(c / total) for c in counts.values())

def query_length(doc):
    return len(doc)

def numeric_terms(doc):
    return any(token.like_num for token in doc)

def quotes(doc):
    return any(token.is_quote for token in doc)

def question_types(doc):
    return any(token.tag_ in ["WP", "WRB"] for token in doc)

def boolean_operators(doc):
    return any(token.text.lower() in ["and", "or", "not"] for token in doc)

def vocabulary_richness(doc):
    """Takes the parsed doc rather than the raw string: the original
    re-ran the spaCy pipeline a second time per query for no reason."""
    tokens = [token.text.lower() for token in doc if token.is_alpha]
    if len(tokens) == 0:
        return 0
    return len(set(tokens)) / len(tokens)

def entity_features(doc):
    counts = Counter(ent.label_ for ent in doc.ents)
    n = len(doc.ents)
    return {
        "ent_PERSON": counts.get("PERSON", 0)/n if n > 0 else 0,
        "ent_ORG": counts.get("ORG", 0)/n if n > 0 else 0,
        "ent_GPE": counts.get("GPE", 0)/n if n > 0 else 0,
        "ent_DATE": counts.get("DATE", 0)/n if n > 0 else 0,
        "ent_MONEY": counts.get("MONEY", 0)/n if n > 0 else 0
    }

def pos_tag_features(doc):
    counts = Counter(token.pos_ for token in doc)
    n = len(doc)
    return {
        "pos_NOUN": counts.get("NOUN", 0)/n if n > 0 else 0,
        "pos_VERB": counts.get("VERB", 0)/n if n > 0 else 0,
        "pos_ADJ": counts.get("ADJ", 0)/n if n > 0 else 0,
        "pos_ADV": counts.get("ADV", 0)/n if n > 0 else 0,
        "pos_PROPN": counts.get("PROPN", 0)/n if n > 0 else 0,
        "pos_NUM": counts.get("NUM", 0)/n if n > 0 else 0
    }


def features(queries_df, ctx=None, batch_size=BATCH_SIZE, verbose=True):
    """
    :param ctx: BM25Context for the collection these queries belong to.
        Defaults to the MS MARCO index.
    :param batch_size: queries per batch through spaCy / T5 / SBERT / GPT-2
        and per BM25 retrieval call.

    A `label` column is copied through when present but is not required:
    applying a trained router only needs the features, and the zero-shot
    BEIR runs have no labels because they have no oracle.
    """
    ctx = ctx or BM25Context()
    rows = []
    total = len(queries_df)
    has_labels = "label" in queries_df.columns

    for start in range(0, total, batch_size):
        chunk = queries_df.iloc[start:start + batch_size]
        qids = chunk["qid"].tolist()
        queries = [str(q) for q in chunk["query"].tolist()]
        labels = chunk["label"].tolist() if has_labels else None

        # nlp.pipe parses the whole batch in one go instead of one call per query
        docs = list(nlp_syntactic.pipe(queries, batch_size=batch_size))
        paraphrase_groups = paraphrase_batch(queries)
        perplexities = perplexity_batch(queries)
        norms = embedding_norm_batch(queries)
        variances = embedding_variance_batch(paraphrase_groups)
        post_retrieval = post_retrieval_features_batch(qids, queries, ctx)

        for i, doc in enumerate(docs):
            feat = {
                "qid": qids[i],
                "query": queries[i],
                "query_length": query_length(doc),
                "numeric_terms": numeric_terms(doc),
                "quotes": quotes(doc),
                "question_types": question_types(doc),
                "boolean_operators": boolean_operators(doc),
                "perplexity": perplexities[i],
                "vocabulary_richness": vocabulary_richness(doc),
                "embedding_norm": norms[i],
                "embedding_variance": variances[i],
                "noun_phrase_density": noun_phrase_density(doc),
                "semantic_density": semantic_density(doc),
                "token_distribution_entropy": token_distribution_entropy(doc),
            }
            if has_labels:
                feat["label"] = labels[i]
            feat.update(pos_tag_features(doc))
            feat.update(entity_features(doc))
            feat.update(idf_features(queries[i], ctx))
            feat.update(post_retrieval[i])
            rows.append(feat)

        if verbose:
            print(f"  {min(start + batch_size, total)}/{total} queries", flush=True)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Extract routing features for a labelled query set")
    parser.add_argument("--input", default="./labeled_queries.parquet",
                        help="labelled queries parquet (needs qid/query/label)")
    parser.add_argument("--output", default="./features.parquet")
    parser.add_argument("--index", default=None,
                        help="Terrier index directory; defaults to the MS MARCO one")
    # Feature extraction is the slowest stage of the pipeline, so the
    # training set is subsampled by default. Evaluation sets are small and
    # must be used whole -- pass --sample 0 for those.
    parser.add_argument("--sample", type=int, default=100_000,
                        help="stratified subsample size; 0 uses every query")
    args = parser.parse_args()

    queries_df = pd.read_parquet(args.input)

    if args.sample and len(queries_df) > args.sample:
        # groupby(...).sample keeps the class proportions and, unlike
        # groupby(...).apply, doesn't trip pandas' deprecation of operating
        # on the grouping column.
        queries_df = queries_df.groupby("label", group_keys=False).sample(
            frac=args.sample / len(queries_df), random_state=42)
        print(f"sampled {len(queries_df)} queries (stratified by label)")

    features_df = features(queries_df, BM25Context(args.index))
    features_df.to_parquet(args.output, index=False)
    print(f"wrote {args.output} with {len(features_df)} rows")

if __name__ == "__main__":
    main()
