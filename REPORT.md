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
