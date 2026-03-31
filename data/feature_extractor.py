import spacy
import numpy
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer




class feature_extractor:
    def __init__(self):
        #spacy pipeline for syntactic features
        self.nlp_syntactic = spacy.load("en_core_web_sm")
        #sentence paraphrase model
        self.tokenizer_paraphrase = AutoTokenizer.from_pretrained("Vamsi/T5_Paraphrase_Paws")
        self.paraphrase_model = AutoModelForSeq2SeqLM.from_pretrained("Vamsi/T5_Paraphrase_Paws")
        #embedding model
        self.embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        #language model
        self.tokenizer_lm = AutoTokenizer.from_pretrained("openai-community/gpt2")
        self.lm = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")

        
    def paraphrase(self, sentence):
        text =  "paraphrase: " + sentence + " </s>"
        encoding = self.tokenizer_paraphrase.encode_plus(text,pad_to_max_length=True, return_tensors="pt")
        input_ids, attention_masks = encoding["input_ids"], encoding["attention_mask"]

        outputs = self.paraphrase_model.generate(
            input_ids=input_ids, attention_mask=attention_masks,
            max_length=256,
            do_sample=True,
            top_k=120,
            top_p=0.95,
            early_stopping=True,
            num_return_sequences=5
        )

        paraphrases = []
        for output in outputs:
            line = self.tokenizer_paraphrase.decode(output, skip_special_tokens=True,clean_up_tokenization_spaces=True)
            paraphrases.append(line)
        
        return paraphrases

    def preretrieval_features(self, query):
        doc = self.nlp_syntactic(query)
        query_embedding = self.embedding_model.encode(query)

        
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