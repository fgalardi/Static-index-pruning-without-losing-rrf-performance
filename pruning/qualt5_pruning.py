import numpy as np
from pyterrier_quality import QualCache



def documents_to_keep(pruning_level=0.30):
    cache = QualCache.from_url('hf:pyterrier-quality/qt5-base.msmarco-passage.cache')
    scores = np.array(cache.quality_scores())
    docnos = cache.docnos()

    n_keep = round(len(scores) * (1 - pruning_level))  # numero di documenti da tenere
    keep_idx = np.argsort(-scores, kind="stable")[:n_keep]
    kept_docnos = list(docnos.fwd[keep_idx])
    return kept_docnos