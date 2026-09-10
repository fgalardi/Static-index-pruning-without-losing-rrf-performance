# Results

## 1. Setup

### 1.1 Collection and retrievers

MS MARCO passage v1, about 8.8M passages. The two systems the router chooses
between are built once and never re-fitted afterwards.

**BM25.** A Terrier index built with Terrier's own stopword list and the Porter
stemmer, retrieved with `wmodel="BM25"`. Queries go through Terrier's own
tokeniser before retrieval rather than a hand-written one, so query and document
segmentation are identical by construction; it also disposes of the characters
Terrier's query parser would otherwise read as operators.

**Dense (biencoder).** `intfloat/e5-base-v2` through `pyterrier_dr`. The
collection is encoded once into a FlexIndex and retrieved by approximate nearest
neighbour (FAISS HNSW).

Both are PyTerrier transformers, which is what makes a router a *filter*: it
labels each query and each branch retrieves only the queries assigned to it. The
ranking a routed query receives is the one its retriever would have produced
anyway — a router is a switch, not a new ranking function. That fact governs how
the significance tests in section 2 have to be read.

### 1.2 Training labels

Labels come from the MS MARCO train queries that carry a judgement. Both
retrievers run to depth 10, nDCG@10 is computed per query, and the label is the
winner:

```
gap = ndcg_bm25 - ndcg_semantic
label = bm25      if gap >  ε
        semantic  if gap < -ε
        (dropped) otherwise,        ε = 0.05
```

The margin is symmetric on purpose: a query the two systems tie on gets no label
and leaves the dataset, rather than being pushed into one class by an asymmetric
"X otherwise" rule, which would inflate that class with cases carrying no signal.

This yields **270,859 labelled training queries**, split 68.1% `semantic` /
31.9% `bm25`. That prior is not incidental — it turns out to carry most of the
gain any router can collect (section 2). The dev split is labelled identically
and used for validation and threshold work.

The evaluation splits are labelled the same way but the judgements behind them
are of a different quality: TREC DL'19 and DL'20 contribute 43 and 54 judged
topics, deeply pooled and graded, of which **87 survive the near-tie filter**.
MS MARCO train, by contrast, has about one judged passage per query — the
consequences of that are measured in section 6.

### 1.3 Query features

32 numeric features per query, in six groups. Only the post-retrieval group
requires an actual retrieval (BM25, top 10); everything else is computed from
the query string alone.

| Group | n | What it measures | Computed with |
|---|---|---|---|
| post_retrieval | 5 | score gap and variance of BM25's top 10, Clarity, NQC, PRF-IDF | qpptk on the BM25 index |
| lexical | 6 | length, idf statistics, vocabulary richness | index statistics |
| syntactic | 12 | POS ratios, named-entity types, noun-phrase density | spaCy `en_core_web_sm` |
| semantic | 3 | embedding norm, embedding variance over 5 paraphrases, semantic density | all-MiniLM-L6-v2, T5 paraphraser |
| structural | 4 | boolean operators, quotes, numeric terms, question type | surface patterns |
| lm_based | 2 | perplexity, token distribution entropy | GPT-2 |

Feature extraction is the slowest stage of the pipeline, so the training pool is
subsampled — 100,000 queries, stratified by label — before it runs. The
evaluation splits are always extracted whole.

Note that `embedding_variance` is computed over paraphrases sampled from the T5
model without a fixed seed, so it is the one feature that differs between two
extractions of the same queries. It is enough to move the feature router by a
few thousandths of nDCG between otherwise identical runs.

### 1.4 The two routers

Both are binary classifiers over the same labels; they differ in what they see.

| | feature_router | neural_router |
|---|---|---|
| input | the 32 numeric features | the raw query string |
| representation | — | frozen sentence embedder |
| model | XGBoost classifier | trainable head on the embedding |
| trained parameters | trees | 99,074 (MiniLM) / 197,378 (DistilBERT) |

The **feature router** is a gradient-boosted tree classifier over the feature
table, which is what makes the leave-one-group-out ablation of section 4
possible.

The **neural router** freezes the embedder and trains only the head, so a
query's embedding never changes during training and the embeddings are computed
once and cached. Two embedders are compared — MiniLM (384-d, contrastively
trained at sentence level) and DistilBERT (768-d) — and two heads: a logistic
regression, which answers "is the routing signal linearly available in this
embedding space?", and an MLP with one 256-unit hidden layer, ReLU, dropout 0.1
and two output logits, trained with cross-entropy and Adam, with early stopping
on a validation split.

## 2. DL'19 + DL'20 (87 topics)

Neural router: MiniLM + MLP head. Feature router: XGBoost. Both trained on the
3,000 training queries with the largest |nDCG gap| between the two retrievers,
drawn within each class so the natural prior is preserved (960 bm25 / 2,040
semantic).

| System | nDCG@10 | MRR | MAP@100 |
|---|---|---|---|
| oracle | 0.6821 | 0.9118 | 0.4238 |
| neural_router | 0.5813 | 0.7944 | 0.3793 |
| feature_router | 0.5799 | 0.8015 | 0.3575 |
| rrf | 0.5780 | 0.8597 | 0.3687 |
| biencoder | 0.5743 | 0.7711 | 0.3625 |
| random | 0.4894 | 0.7450 | 0.2743 |
| bm25 | 0.4614 | 0.7875 | 0.2817 |

### Significance vs neural_router (α = 0.05)

Each row is a paired test on the 87 per-topic values. The test is chosen per
comparison: Wilcoxon signed-rank, or a paired t-test where the differences pass
a Shapiro-Wilk check (only MAP@100 vs rrf, marked †). The p-values are not
adjusted for multiplicity, since every comparison is read on its own rather
than as "the router beat at least one of these".

| vs | nDCG@10 Δ | p | MAP@100 Δ | p | MRR Δ | p |
|---|---|---|---|---|---|---|
| bm25 | +0.1198 | **0.00079** | +0.0976 | **0.0015** | +0.0070 | 0.815 |
| random | +0.0918 | **0.0026** | +0.1050 | **0.000052** | +0.0495 | 0.169 |
| biencoder | +0.0070 | 0.674 | +0.0168 | 0.263 | +0.0234 | 0.244 |
| rrf | +0.0033 | 0.556 | +0.0106 | 0.501 † | −0.0652 | **0.0081** |
| feature_router | +0.0014 | 0.881 | +0.0218 | 0.351 | −0.0070 | 0.765 |

Against the biencoder the routers leave most queries with the dense retriever,
so the paired differences are exactly zero there and the test rests on the
handful of diverted queries only. Non-significance in that row is absence of
evidence, not evidence of equivalence.

### Routing decision

| Router | accuracy | ms/query |
|---|---|---|
| neural_router | 0.632 | 0.057 |
| feature_router | 0.609 | 0.025 |

Rows are the true class, columns the predicted one. Reading down a column gives
precision, across a row gives recall.

**neural_router** — 8 of the 87 topics diverted to BM25, 4 of them correctly
(precision 0.500, recall 0.125).

| | pred bm25 | pred semantic | total |
|---|---|---|---|
| true bm25 | 4 | 28 | 32 |
| true semantic | 4 | 51 | 55 |
| total | 8 | 79 | 87 |

**feature_router** — 14 of the 87 topics diverted to BM25, 6 of them correctly
(precision 0.429, recall 0.188).

| | pred bm25 | pred semantic | total |
|---|---|---|---|
| true bm25 | 6 | 26 | 32 |
| true semantic | 8 | 47 | 55 |
| total | 14 | 73 | 87 |

## 3. DL'19 + DL'20, balanced training set (87 topics)

The same selection rule and the same 3,000 queries' worth of training, drawn
50/50 instead of at the natural prior (1,500 bm25 / 1,500 semantic). Features,
encoder, head, hyper-parameters and evaluation are identical to section 2.

| System | nDCG@10 | MRR | MAP@100 |
|---|---|---|---|
| oracle | 0.6821 | 0.9118 | 0.4238 |
| rrf | 0.5780 | 0.8597 | 0.3687 |
| biencoder | 0.5743 | 0.7711 | 0.3625 |
| neural_router | 0.5532 | 0.8047 | 0.3679 |
| feature_router | 0.5394 | 0.7979 | 0.3298 |
| random | 0.4894 | 0.7450 | 0.2743 |
| bm25 | 0.4614 | 0.7875 | 0.2817 |

### Significance vs neural_router (α = 0.05)

| vs | nDCG@10 Δ | p | MAP@100 Δ | p | MRR Δ | p |
|---|---|---|---|---|---|---|
| bm25 | +0.0918 | **0.0020** | +0.0862 | **0.0013** | +0.0172 | 0.647 |
| random | +0.0638 | 0.051 | +0.0937 | **0.00050** | +0.0598 | 0.083 |
| biencoder | −0.0211 | 0.293 | +0.0054 | 0.939 | +0.0336 | 0.298 |
| rrf | −0.0248 | 0.534 | −0.0008 | 0.963 † | −0.0550 | **0.028** |
| feature_router | +0.0138 | 0.513 | +0.0382 | 0.191 | +0.0068 | 0.878 |

### Routing decision

| Router | accuracy | ms/query |
|---|---|---|
| neural_router | 0.563 | 0.061 |
| feature_router | 0.517 | 0.028 |

**neural_router** — 34 of the 87 topics diverted to BM25, 14 of them correctly
(precision 0.412, recall 0.438).

| | pred bm25 | pred semantic | total |
|---|---|---|---|
| true bm25 | 14 | 18 | 32 |
| true semantic | 20 | 35 | 55 |
| total | 34 | 53 | 87 |

**feature_router** — 32 of the 87 topics diverted to BM25, 11 of them correctly
(precision 0.344, recall 0.344).

| | pred bm25 | pred semantic | total |
|---|---|---|---|
| true bm25 | 11 | 21 | 32 |
| true semantic | 21 | 34 | 55 |
| total | 32 | 55 | 87 |

Balancing multiplies the diverted queries — from 8 to 34 for the neural router,
from 14 to 32 for the feature router — while pushing precision on the bm25
class below 0.5 in both cases. Since a diverted query contributes its own nDCG
difference, positive when the diversion was right and negative when it was
wrong, diverting more at a precision under one half subtracts rather than adds:
both routers end up below the biencoder on nDCG@10 and MAP@100. MRR is the
exception, and moves the other way for the same reason — BM25 has the higher
MRR of the two retrievers here (0.7875 vs 0.7711), so sending it more queries
helps the one metric it is strong on.

## 4. Leave-one-group-out ablation

Baseline, all 32 features: F1 = 0.8254

| Group | dropped | F1 without | contribution |
|---|---|---|---|
| post_retrieval | 5 | 0.8100 | **+0.01544** |
| syntactic | 12 | 0.8254 | −0.00004 |
| lexical | 6 | 0.8295 | −0.00415 |
| structural | 4 | 0.8295 | −0.00415 |
| semantic | 3 | 0.8301 | −0.00471 |
| lm_based | 2 | 0.8345 | −0.00907 |

The post-retrieval group is the only one that carries signal, and it carries an
order of magnitude more of it than any group ever did on the full training
pool. Those five features describe what BM25 actually returned — score gap and
variance, Clarity, NQC, PRF-IDF — so they are only available once a retrieval
has been run. Every other group has a contribution at or below zero: dropping
it leaves the classifier no worse.

## 5. BEIR zero-shot

Full test sets, no labels, no ε filter. `arguana` and `scidocs` not run.

### nDCG@10

| Collection | bm25 | biencoder | rrf | feature_router | neural_router |
|---|---|---|---|---|---|
| fiqa | 0.2526 | 0.3780 | 0.2883 | 0.3327 | 0.3773 |
| nfcorpus | 0.3282 | 0.3482 | 0.3462 | 0.3434 | 0.3532 |
| scifact | 0.6839 | 0.7058 | 0.6893 | 0.7061 | 0.7112 |
| trec-covid | 0.6295 | 0.6917 | 0.6467 | 0.6388 | 0.7065 |

### MRR

| Collection | bm25 | biencoder | rrf | feature_router | neural_router |
|---|---|---|---|---|---|
| fiqa | 0.3211 | 0.4631 | 0.3643 | 0.4131 | 0.4625 |
| nfcorpus | 0.5323 | 0.5447 | 0.5567 | 0.5460 | 0.5557 |
| scifact | 0.6477 | 0.6756 | 0.6642 | 0.6715 | 0.6785 |
| trec-covid | 0.8708 | 0.8983 | 0.8752 | 0.8408 | 0.9183 |

### MAP@100

| Collection | bm25 | biencoder | rrf | feature_router | neural_router |
|---|---|---|---|---|---|
| fiqa | 0.2086 | 0.3212 | 0.2419 | 0.2770 | 0.3211 |
| nfcorpus | 0.1463 | 0.1634 | 0.1612 | 0.1575 | 0.1639 |
| scifact | 0.6376 | 0.6663 | 0.6483 | 0.6633 | 0.6699 |
| trec-covid | 0.0850 | 0.0976 | 0.0861 | 0.0914 | 0.0998 |

### nDCG@10 relative to biencoder

| Collection | bm25 | rrf | feature_router | neural_router |
|---|---|---|---|---|
| fiqa | −0.1254 | −0.0897 | −0.0453 | −0.0007 |
| nfcorpus | −0.0200 | −0.0020 | −0.0049 | +0.0050 |
| scifact | −0.0219 | −0.0165 | +0.0003 | +0.0054 |
| trec-covid | −0.0622 | −0.0450 | −0.0529 | +0.0148 |

## 6. Unjudged near-duplicates in the training qrels

MS MARCO train carries about one judged passage per query. When the collection
holds a second passage saying the same thing and nobody judged it, a retriever
that ranks the twin first scores zero — it is penalised for a correct result,
and the label built on that score records the wrong winner. This section
measures how often that happens and what it costs.

**The procedure.** For every query, BM25 and the biencoder each retrieve their
top 10. The two lists are merged and the judged passage itself removed, leaving
the candidates the retrievers put in front of the user without anyone having
judged them. Each of those candidates is then compared against the one passage
the qrels do mark relevant for that query. Whatever clears both tests below is
counted as a near-duplicate of it; nDCG@10 is recomputed for both systems with
those passages counted as relevant too, and the label re-derived with the same
symmetric ε = 0.05 rule.

**The two tests.** A candidate has to pass both a semantic and a lexical check.
The semantic one is the cosine similarity between the two passages' embeddings.
The lexical one is *containment*, the overlap coefficient between their sets of
content tokens:

```
containment(A, B) = |A ∩ B| / min(|A|, |B|)
```

The conjunction matters. Cosine similarity alone drifts into "related topic":
two passages about European capitals and museums can reach 0.95 while sharing
almost no wording. Containment alone fires on shared boilerplate. Together they
keep essentially only passages that say the same thing in the same words.

All figures are a **lower bound**: only duplicates the retrievers actually
returned inside the top 10 are visible here, and only those can affect an
nDCG@10 label anyway.

### 6.1 Incidence, at two operating points

| | strict (cos ≥ 0.90, containment ≥ 0.70) | loose (cos ≥ 0.80, containment ≥ 0.50) |
|---|---|---|
| queries with ≥1 unjudged near-duplicate | 25.7% | 40.8% |
| with a near-duplicate **above** the judged passage | 19.1% | 31.5% |
| … for BM25 | 9.6% | 17.9% |
| … for the dense retriever | 13.7% | 23.1% |
| mean near-duplicates per query | 0.451 | 0.924 |

### 6.2 Effect on the labels

| | strict | loose |
|---|---|---|
| labels that change | 7.8% | 16.0% |
| **winner flips outright** | **1.0%** | **2.0%** |
| decided → near-tie (label lost) | 1.1% | 1.7% |
| near-tie → decided (label gained) | 5.8% | 12.3% |

Label distribution, before → after:

| | strict | loose |
|---|---|---|
| tie | 0.459 → 0.412 | 0.459 → 0.353 |
| semantic | 0.371 → 0.404 | 0.371 → 0.447 |
| bm25 | 0.171 → 0.184 | 0.171 → 0.200 |
