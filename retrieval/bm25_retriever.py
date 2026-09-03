from pathlib import Path
import pyterrier as pt
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.dataset_loader import load_msmarco_corpus
import re

def clean_terrier_query(row):
    """
    Strips characters Terrier's query parser treats as operators (":" for
    fields, "+"/"-", "^", quotes) so they are read as plain text.

    NOTE the argument is the whole ROW, not the query string: that is what
    pt.apply.query hands to its function ("a Panda Series or dict
    representing the attributes of the query"). Taking it as a string and
    calling str() on it silently produced the Series' repr -- column names,
    dtype and all -- and fed that to BM25 as the query.
    """
    q = str(row["query"])
    q = q.replace(":", " ")
    q = re.sub(r"[^A-Za-z0-9\s]", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q

class BM25Retriever:
    def __init__(self, index_path=None):
        """:param index_path: Terrier index directory. Defaults to the
        MS MARCO index; pass a per-collection path for the BEIR runs."""
        base_dir = Path(__file__).resolve().parent.parent
        self.index_path = Path(index_path) if index_path else base_dir / "index_3docs"
          
        
    def build_index(self, dataset_df):
        #indexing
        indexer = pt.terrier.IterDictIndexer(str(self.index_path), overwrite=True, stopwords=pt.terrier.TerrierStopwords.terrier, stemmer=pt.terrier.TerrierStemmer.porter)
        indexer.index(dataset_df.to_dict(orient="records"))


    def index(self):
        return pt.IndexFactory.of(str(self.index_path))
    
    def retriever(self,num_results):
        #loading index
        index = pt.IndexFactory.of(str(self.index_path))

        #retriever
        return (pt.apply.query(clean_terrier_query) >> pt.terrier.Retriever(index, wmodel="BM25",num_results=num_results))
    
    def transformer(self,num_results):
        retriever = self.retriever(num_results)
        return (pt.apply.generic(lambda df: df[df["route"] == "bm25"]) >> retriever)
    
    
def main():
    bm25 = BM25Retriever()
    path = Path("/data/collections/MSMARCO/passage/collection.tsv")
    corpus = load_msmarco_corpus(path)
    bm25.build_index(corpus)

if __name__ == "__main__":
    main()

