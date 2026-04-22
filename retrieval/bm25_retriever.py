from pathlib import Path
import pyterrier as pt




class BM25Retriever:
    def __init__(self):
        #capire come fare con i percorsi relativi
        base_dir = Path(__file__).resolve().parent.parent
        self.index_path = base_dir / "index_3docs"
          
        
    def build_index(self, dataset_df):
        #indexing
        indexer = pt.terrier.IterDictIndexer(str(self.index_path), overwrite=True, stopwords=pt.terrier.TerrierStopwords.terrier, stemmer=pt.terrier.TerrierStemmer.porter)
        indexer.index(dataset_df[["docno", "text"]].to_dict(orient="records"))


    def retriever(self,num_results=10):
        #loading index
        index = pt.IndexFactory.of(str(self.index_path))

        #retriever
        return pt.terrier.Retriever(index, wmodel="BM25",num_results=num_results, stopwords=pt.terrier.TerrierStopwords.terrier, stemmer=pt.terrier.TerrierStemmer.porter)
    
    def bm25_transformer(self):
        retriever = self.retriever()
        return (pt.apply.generic(lambda df: df[df["route"] == "bm25"]) >> retriever)
    
    
