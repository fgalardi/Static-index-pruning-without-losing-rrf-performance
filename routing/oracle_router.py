import sys
import os
import pandas as pd
import pyterrier as pt
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import ID2LABEL


class OracleRouter:
    """
    Upper bound rather than a deployable router: it picks the retriever that
    actually performed better for each query, which requires knowing the
    qrels. Its purpose is to bound how much a perfect router could gain, and
    therefore how much headroom the real routers still have.

    No retrieval is re-run here: data/label_generator.py already compares
    nDCG@10 of both retrievers per query and stores the winner in the `label`
    column, so the oracle decision is exactly that column.

    Two caveats worth stating when reporting results:
      * label_generator uses `semantic > bm25 + epsilon` (epsilon=0.05), so
        near-ties are given to BM25. This is a *cost-aware* oracle that
        prefers the cheap retriever unless the dense one is clearly better,
        not a pure argmax oracle (which would be epsilon=0).
      * It is an upper bound only for the metric it was built from
        (nDCG@10) and only among routers that pick one of the two systems.
        It can lose to BM25 on map_cut_100, and it does NOT bound the RRF
        fusion, which can produce rankings neither system generates alone.
    """

    LABEL_COLUMN = "label"

    def _routes(self, df: pd.DataFrame) -> pd.Series:
        if self.LABEL_COLUMN not in df.columns:
            raise KeyError(
                f"OracleRouter needs the '{self.LABEL_COLUMN}' column (the ground-truth "
                f"winner written by data/label_generator.py) in the topics dataframe, "
                f"got columns: {list(df.columns)}")
        labels = df[self.LABEL_COLUMN]
        # Branches filter on the strings "bm25"/"semantic"; map back if the
        # labels have already been encoded to 0/1.
        if pd.api.types.is_numeric_dtype(labels):
            return labels.astype(int).map(ID2LABEL)
        return labels

    def transformer(self):
        return pt.apply.generic(lambda df: df.assign(route=self._routes(df)))
