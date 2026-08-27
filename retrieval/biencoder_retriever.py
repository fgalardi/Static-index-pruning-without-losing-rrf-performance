import pyterrier_dr
import pyterrier as pt
from pathlib import Path
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.dataset_loader import load_msmarco_corpus


class BiEncoderRetriever:
        
    def __init__(self, index_path="my_index.flex", model_path="./e5-base-v2"):
        """:param index_path: FlexIndex directory. Defaults to the MS MARCO
        index; pass a per-collection path for the BEIR runs."""
        self.index_path = str(index_path)
        self.index = pyterrier_dr.FlexIndex(self.index_path)
        #provare ad usare intfloat/e5-base-v2
        self.model = pyterrier_dr.E5(model_path)
        #self.model = pyterrier_dr.SBertBiEncoder('sentence-transformers/all-MiniLM-L6-v2')

# indexing: resta uguale
    def build_index(self, dataset_df):
        indexer = self.model.doc_encoder() >> self.index.indexer(mode="overwrite")
        indexer.index(dataset_df.to_dict(orient="records"))


   
# retrieval con FAISS HNSW
    def retriever(self,num_results):
        #return self.model.query_encoder() >> self.index.retriever(num_results=num_results)

# da usare in ambiente linux con wsl
        return self.model.query_encoder() >> self.index.faiss_hnsw_retriever(num_results=num_results)

    def transformer(self,num_results):
        retriever = self.retriever(num_results)
        return (pt.apply.generic(lambda df: df[df["route"] == "semantic"]) >> retriever)



def main():
    biencoder = BiEncoderRetriever()
    path = Path("/data/collections/MSMARCO/passage/collection.tsv")
    corpus = load_msmarco_corpus(path)
    biencoder.build_index(corpus)

if __name__ == "__main__":
    main()