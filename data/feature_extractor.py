import spacy
import numpy
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer




class feature_extractor:
    def __init__(self):
        #spacy pipeline for syntactic features
        self.nlp_syntactic = spacy.load("en_core_web_sm")
        #sentence paraphrase model
        self.tokenizer = AutoTokenizer.from_pretrained("Vamsi/T5_Paraphrase_Paws")
        self.paraphrase_model = AutoModelForSeq2SeqLM.from_pretrained("Vamsi/T5_Paraphrase_Paws")
        #embedding model
        self.embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


#nlp = spacy.load("en_core_web_sm")
#print(nlp.pipe_names)
#doc = nlp("This is a sentence.")
#for token in doc:
    #print(token.text, token.lemma_, token.pos_, token.tag_, token.dep_,
            #token.shape_, token.is_alpha, token.is_stop)


nlp = spacy.load("en_core_web_trf")

#for doc in nlp.pipe(["some text", "some other text"]):
    #tokvecs = doc._.trf_data.last_hidden_layer_state.dataXd
    #print(tokvecs.shape)
    #print(type(tokvecs))
#print(last_hidden.data)


query = "some other text playing"
doc = nlp(query)

X = doc._.trf_data.last_hidden_layer_state.dataXd   # (n_subtokens, 768)
print(X.shape)   # (n_subtokens, 768)
query_embedding = X.mean(axis=0)                    # (768,)

norma = numpy.linalg.norm(query_embedding)
print(query_embedding.shape)   # (768,)
print(norma)