from pathlib import Path
import pyterrier as pt
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.dataset_loader import load_msmarco_corpus

# Queries are put through pt.rewrite.tokenise() before retrieval, i.e.
# Terrier's OWN tokeniser -- the one that built the index. That guarantees
# by construction that queries and documents are segmented identically, and
# it also disposes of the characters Terrier's query parser would otherwise
# read as operators (":" for fields, "+"/"-", "^", quotes), since the
# tokeniser emits alphanumeric tokens only.
#
# The previous hand-rolled regex approximated this, but tokenised
# differently from the index in edge cases (contractions, non-ASCII), and
# being wired through pt.apply.query it received the whole ROW rather than
# the query string -- silently feeding BM25 the Series' repr.
#
# Note matchop=False is deliberate: matchop wraps terms so they match
# literally, which is meant for pretokenised indexes and would BYPASS the
# term pipeline. Without it the tokens go through the index's own
# stopword+Porter pipeline, which is what keeps them aligned.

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
        return (pt.rewrite.tokenise() >> pt.terrier.Retriever(index, wmodel="BM25", num_results=num_results))
    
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

