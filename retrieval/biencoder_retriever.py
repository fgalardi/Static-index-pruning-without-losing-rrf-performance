import pyterrier_dr
import pyterrier as pt
import numpy as np
from pathlib import Path
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.dataset_loader import load_nfcorpus_corpus, load_msmarco_corpus


class BiEncoderRetriever:

    def __init__(self, index_path="my_index.flex", model_path="./tas-b", kept_docnos=None):
        """:param index_path: FlexIndex directory.
        :param kept_docnos: docno sopravvissuti al pruning (es. output di QDS).
            None = indice completo. L'indice fisico e' sempre quello completo:
            il pruning e' applicato come maschera in retrieval."""
        self.index_path = str(index_path)
        self.index = pyterrier_dr.FlexIndex(self.index_path)
        self.model = pyterrier_dr.TasB(model_path)
        self.kept_docnos = None if kept_docnos is None else set(kept_docnos)
        self.mask = None

    # indexing: resta uguale, si fa una volta sola sull'intera collezione
    def build_index(self, dataset_df):
        indexer = self.model.doc_encoder() >> self.index.indexer(mode="overwrite")
        indexer.index(dataset_df.to_dict(orient="records"))

    # maschera 0/1 lunga quanto l'indice: 1 = documento sopravvissuto al pruning
    def _build_mask(self):
        docnos, _meta = self.index.payload(return_dvecs=False)
        mask = np.zeros(len(self.index), dtype=np.float32)
        mask[docnos.inv[np.array(sorted(self.kept_docnos))]] = 1
        return mask

    # retrieval esatto, con maschera se c'e' pruning
    def retriever(self, num_results):
        if self.kept_docnos is None:
            return self.model.query_encoder() >> self.index.retriever(num_results=num_results)

        if self.mask is None:
            self.mask = self._build_mask()
        kept = self.kept_docnos
        return (self.model.query_encoder()
                >> self.index.retriever(num_results=num_results, mask=self.mask)
                # la maschera azzera i punteggi ma non esclude: tolgo i potati
                >> pt.apply.generic(lambda df: df[df["docno"].isin(kept)]))

    def transformer(self, num_results):
        retriever = self.retriever(num_results)
        return (pt.apply.generic(lambda df: df[df["route"] == "semantic"]) >> retriever)


def main():
    biencoder = BiEncoderRetriever()
    corpus = load_msmarco_corpus("/data/collections/MSMARCO/passage/collection.tsv")
    biencoder.build_index(corpus)

if __name__ == "__main__":
    main()