from pathlib import Path
import pyterrier as pt
import pyterrier_pisa
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.dataset_loader import load_msmarco_corpus
from pruning.qualt5_pruning import documents_to_keep
import pandas as pd

# PISA tokenizza da se' sia i documenti in indicizzazione sia le query in
# retrieval, con lo stesso tokenizer + stemmer + stopword salvati nella
# config dell'indice: niente pt.rewrite.tokenise() e niente problemi con gli
# operatori del query parser di Terrier.
# Recupero con BlockMaxWAND (default di PISA), che e' esatto: stesso top-k
# di una valutazione esaustiva, solo piu' veloce.

class BM25Retriever:
    def __init__(self, index_path=None, threads=8, kept_docnos=None):
        """:param index_path: directory dell'indice PISA (una per livello di pruning).
        :param threads: thread per indicizzazione e retrieval."""
        base_dir = Path(__file__).resolve().parent.parent
        self.index_path = Path(index_path) if index_path else base_dir / "index_pisa"
        self.threads = threads
        self.kept_docnos = None if kept_docnos is None else set(map(str, kept_docnos))

    def build_index(self, dataset_df, kept_docnos=None):
        """:param kept_docnos: docno sopravvissuti al pruning. None = indice completo."""
        if kept_docnos is not None:
            dataset_df = dataset_df[dataset_df["docno"].isin(set(kept_docnos))]
        index = pyterrier_pisa.PisaIndex(str(self.index_path), text_field="text",
                                         stemmer="porter2", stops="terrier",
                                         threads=self.threads, overwrite=True)
        index.index(dataset_df.to_dict(orient="records"))

    def index(self):
        return pyterrier_pisa.PisaIndex(str(self.index_path), threads=self.threads)

    def retriever(self, num_results):
        if self.kept_docnos is None:
            return self.index().bm25(num_results=num_results)
        return pt.apply.generic(lambda topics: self._masked_search(topics, num_results))

    def transformer(self, num_results):
        retriever = self.retriever(num_results)
        return (pt.apply.generic(lambda df: df[df["route"] == "bm25"]) >> retriever)

    def _masked_search(self, topics, num_results):
        """Top-num_results fra i soli documenti tenuti, con i punteggi dell'indice completo.
        Recupera a profondita' crescente: una query e' finita quando ha num_results
        documenti tenuti, oppure quando l'indice completo non ne ha altri (run non piena)."""
        index, kept = self.index(), self.kept_docnos
        depth = 2 * num_results
        todo, done = topics, []
        while len(todo):
            res = index.bm25(num_results=depth)(todo)
            n_all = res.groupby("qid").size().reindex(todo["qid"], fill_value=0)
            res = res[res["docno"].isin(kept)]
            n_kept = res.groupby("qid").size().reindex(todo["qid"], fill_value=0)
            ok = (n_kept >= num_results) | (n_all < depth)       # basta, oppure l'indice e' esaurito
            done.append(res[res["qid"].isin(ok[ok].index)])
            todo = todo[todo["qid"].isin(ok[~ok].index)]
            if len(todo):
                print(f"  {len(todo)} query rifatte con profondita' {depth * 2}")
            depth *= 2
        out = pd.concat(done, ignore_index=True)
        out = (out.sort_values(["qid", "score"], ascending=[True, False], kind="stable")
                  .groupby("qid").head(num_results))
        return pt.model.add_ranks(out)


def main():
    bm25 = BM25Retriever("index_pisa_qt5_70")
    corpus = load_msmarco_corpus("/data/collections/MSMARCO/passage/collection.tsv")
    bm25.build_index(corpus,kept_docnos=documents_to_keep(0.70))
    """
    for pruned in (0.10, 0.20, 0.40, 0.50, 0.60):
        path = f"index_pisa_qt5_{round(pruned * 100)}"
        BM25Retriever(path).build_index(corpus, kept_docnos=documents_to_keep(pruned))
        print("fatto:", path)
"""
if __name__ == "__main__":
    main()