import pyterrier_dr




class BiEncoderRetriever:
        
    def __init__(self):
        #dataset_loader = DatasetLoader()
        #dataset_df = dataset_loader.create_dataframe()
    
        self.index = pyterrier_dr.FlexIndex('my_index.flex')
        #provare ad usare intfloat/e5-base-v2
        self.model = pyterrier_dr.SBertBiEncoder('intfloat/e5-base-v2')
        #self.model = pyterrier_dr.SBertBiEncoder('sentence-transformers/all-MiniLM-L6-v2')

# indexing: resta uguale
    def build_index(self, dataset_df):
        indexer = self.model.doc_encoder() >> self.index.indexer(mode="overwrite")
        indexer.index(dataset_df.to_dict(orient="records"))


   
# retrieval con FAISS HNSW
    def retriever(self,num_results=10):
        #return self.model.query_encoder() >> self.index.retriever(num_results=num_results)

# da usare in ambiente linux con wsl
        return self.model.query_encoder() >> self.index.faiss_hnsw_retriever(num_results=num_results)

    def biencoder_transformer(self):
        retriever = self.retriever()
        return (pt.apply.generic(lambda df: df[df["route"] == "semantic"]) >> retriever)





