# Results

Neural router: MiniLM + MLP head, hard targets. Feature router: XGBoost, hard targets.

## 1. DL'19 + DL'20 (87 topics)

| System | nDCG@10 | MRR | MAP@100 |
|---|---|---|---|
| oracle | 0.6821 | 0.9118 | 0.4238 |
| feature_router | 0.5838 | 0.8171 | 0.3729 |
| neural_router | 0.5809 | 0.7976 | 0.3735 |
| rrf | 0.5780 | 0.8597 | 0.3687 |
| biencoder | 0.5743 | 0.7711 | 0.3625 |
| random | 0.5039 | 0.7556 | 0.2913 |
| bm25 | 0.4614 | 0.7875 | 0.2817 |

### Significance vs neural_router (Wilcoxon, Holm, α = 0.05)

| vs | nDCG@10 Δ | p(Holm) | MAP@100 Δ | p(Holm) | MRR Δ | p(Holm) |
|---|---|---|---|---|---|---|
| bm25 | +0.1194 | **0.0036** | +0.0918 | **0.0075** | +0.0101 | 1.000 |
| random | +0.0770 | **0.0334** | +0.0822 | **0.0075** | +0.0421 | 1.000 |
| biencoder | +0.0066 | 1.000 | +0.0110 | 0.710 | +0.0265 | 0.687 |
| rrf | +0.0029 | 0.934 | +0.0048 | 1.000 | −0.0620 | 0.200 |
| feature_router | −0.0029 | 1.000 | +0.0006 | 0.594 | −0.0194 | 1.000 |

### Headroom vs oracle

| Metric | best single | oracle | headroom | feature_router | neural_router | rrf |
|---|---|---|---|---|---|---|
| nDCG@10 | 0.5743 | 0.6821 | +0.1079 | +0.0095 (8.8%) | +0.0066 (6.1%) | +0.0037 (3.4%) |
| MRR | 0.7875 | 0.9118 | +0.1243 | +0.0296 (23.8%) | +0.0101 (8.2%) | +0.0722 (58.1%) |
| MAP@100 | 0.3625 | 0.4238 | +0.0613 | +0.0104 (16.9%) | +0.0110 (17.9%) | +0.0062 (10.1%) |

### Routing decision

| Router | macro-F1 | F1(sem) | accuracy | ms/query |
|---|---|---|---|---|
| neural_router | 0.521 | 0.785 | 0.667 | 0.061 |
| feature_router | 0.483 | 0.738 | 0.609 | 0.029 |
| always-semantic | — | 0.775 | 0.632 | — |

## 2. XGBoost gain importance (uniform = 0.0312)

| Feature | gain | Feature | gain |
|---|---|---|---|
| score_variance | 0.1334 | token_distribution_entropy | 0.0303 |
| question_types | 0.0550 | noun_phrase_density | 0.0303 |
| min_idf | 0.0524 | nqc | 0.0303 |
| boolean_operators | 0.0390 | idf_variance | 0.0288 |
| semantic_density | 0.0372 | ent_PERSON | 0.0287 |
| query_length | 0.0370 | avg_idf | 0.0282 |
| max_idf | 0.0356 | ent_GPE | 0.0351 |
| pos_PROPN | 0.0314 | | |

## 3. Leave-one-group-out ablation

Baseline, all 32 features: F1 = 0.8043

| Group | dropped | F1 without | contribution |
|---|---|---|---|
| lexical | 6 | 0.8019 | +0.00234 |
| structural | 4 | 0.8029 | +0.00136 |
| semantic | 3 | 0.8036 | +0.00069 |
| lm_based | 2 | 0.8036 | +0.00064 |
| post_retrieval | 5 | 0.8041 | +0.00018 |
| syntactic | 12 | 0.8046 | −0.00034 |

## 4. BEIR zero-shot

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

## 5. Unjudged near-duplicates in the training qrels

MS MARCO train carries about one judged passage per query. When the collection
holds a second passage saying the same thing and nobody judged it, a retriever
that ranks the twin first scores zero — it is penalised for a correct result,
and the label built on that score records the wrong winner. This section
measures how often that happens and what it costs.

Measured by `evaluation/false_negatives.py` on 5000 randomly drawn training
queries (seed 42). Per query: retrieve the top-10 with both systems, take the
union minus the judged passage, and compare every candidate against the judged
one. A candidate counts as a near-duplicate only if it clears **both** a dense
and a lexical test. The dense judge is `all-MiniLM-L6-v2`, deliberately **not**
the E5 model under evaluation: measuring similarity in the space the dense
retriever ranks in would favour it by construction. nDCG@10 is then recomputed
with the near-duplicates counted as relevant, and the label re-derived with the
same symmetric ε = 0.05 rule.

All figures are a **lower bound**: only duplicates the retrievers actually
returned inside the top-10 are visible, and only those can affect an nDCG@10
label.

### 5.1 Incidence, at two operating points

| | strict (cos ≥ 0.90, containment ≥ 0.70) | loose (cos ≥ 0.80, containment ≥ 0.50) |
|---|---|---|
| queries with ≥1 unjudged near-duplicate | 25.7% | 40.8% |
| with a near-duplicate **above** the judged passage | 19.1% | 31.5% |
| … for BM25 | 9.6% | 17.9% |
| … for the dense retriever | 13.7% | 23.1% |
| mean near-duplicates per query | 0.451 | 0.924 |

### 5.2 Sensitivity of the incidence to the thresholds

| cosine | containment | queries affected | pairs |
|---|---|---|---|
| 0.95 | 0.80 | 18.4% | 1493 |
| 0.90 | 0.70 | 25.7% | 2256 |
| 0.85 | 0.60 | 32.3% | 3084 |
| 0.80 | 0.50 | 40.8% | 4619 |

Growth is smooth (+7.3, +6.6, +8.5 points per step) with no knee and no
plateau: similarity here is a continuum, not two separable populations. The
operating point is therefore not fragile — neighbouring thresholds give the
same order of magnitude — but no threshold can claim to have found *all* the
duplicates. The honest statement is the range with a declared operating point.

### 5.3 Effect on the labels

| | strict | loose |
|---|---|---|
| labels that change | 7.8% | 16.0% |
| **winner flips outright** | **1.0%** | **2.0%** |
| decided → near-tie (label lost) | 1.1% | 1.7% |
| near-tie → decided (label gained) | 5.8% | 12.3% |
| mean \|nDCG gap\| before → after | 0.2718 → 0.3028 | 0.2718 → 0.3247 |

Label distribution, before → after:

| | strict | loose |
|---|---|---|
| tie | 0.459 → 0.412 | 0.459 → 0.353 |
| semantic | 0.371 → 0.404 | 0.371 → 0.447 |
| bm25 | 0.171 → 0.184 | 0.171 → 0.200 |

### 5.4 Reading

**Missing judgements do not overturn the routing labels.** Widening the
definition until the incidence grows by 59% (25.7% → 40.8%) still leaves the
share of outright flipped winners at 2.0%. At the loose setting the criterion
is no longer selecting duplicates but plausibly-relevant unjudged passages in
general — and even counting all of those as relevant, the per-query winner
barely moves. This closes the hypothesis: qrels sparsity is not the source of
the label noise the routers are failing on.

**What the missing judgements do instead is suppress labels.** The dominant
effect is near-ties becoming decided (5.8% strict, 12.3% loose), with the tie
share falling from 45.9% to 35.3%. Expanding the qrels is therefore not a
correction but an enlargement: it would recover roughly an eighth of the
training set that the ε filter currently discards.

**The incompleteness is directional, not random.** The dense retriever is hit
harder than BM25 at both operating points (13.7% vs 9.6%; 23.1% vs 17.9%), and
correcting for it moves the `semantic` share up by 3.3 points (strict) and 7.6
points (loose) against 1.3 and 2.9 for `bm25`. Since the effect survives a
doubling of the threshold width, it is not a tuning artefact: the sparse
judgements of MS MARCO **systematically understate the dense retriever**. That
bears on the validity of lexical-vs-dense comparisons on this collection in
general, not only on the routing labels derived from them.

**The measurement is degraded, and by a measurable amount.** The mean absolute
nDCG gap between the two systems rises from 0.2718 to 0.3247 once the missing
judgements are counted: with complete judgements the per-query decision is
substantially sharper than the qrels make it look.

### 5.5 Reproducing

```bash
python evaluation/false_negatives.py --sample 5000
python evaluation/false_negatives.py --sample 5000 --cos 0.80 --containment 0.50 \
    --out-prefix ./false_negatives_loose
```

The pair-level parquet keeps every candidate above cosine 0.70 with its
similarity and containment, so section 5.2 can be recomputed at other
thresholds without re-running retrieval. The per-query parquet stores the
before/after nDCG and labels behind sections 5.1 and 5.3.
