import spacy
import numpy
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM, pipeline
from sentence_transformers import SentenceTransformer
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.bm25_retriever import BM25Retriever
import pyterrier_qpp as qpp



class feature_extractor:
    def __init__(self):
        #spacy pipeline for syntactic features
        self.nlp_syntactic = spacy.load("en_core_web_sm")
        #sentence paraphrase model
        self.tokenizer_paraphrase = AutoTokenizer.from_pretrained("Vamsi/T5_Paraphrase_Paws")
        self.paraphrase_model = AutoModelForSeq2SeqLM.from_pretrained("Vamsi/T5_Paraphrase_Paws")
        self.paraphrase_pipeline = pipeline("text2text-generation", model="Vamsi/T5_Paraphrase_Paws")#se voglio usare la pipeline
        #embedding model
        self.embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        #language model
        self.tokenizer_lm = AutoTokenizer.from_pretrained("openai-community/gpt2")
        self.lm = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
        self.lm_pipeline = pipeline("text-generation", model="openai-community/gpt2")#se voglio usare la pipeline
        self.retriever = BM25Retriever().retriever()

        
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
    def query_embedding_norm(self, query):
        query_embedding = self.embedding_model.encode(query)
        norm = numpy.linalg.norm(query_embedding)
        return norm

    def query_embedding_variance(self,paraphrases):
        embeddings = self.embedding_model.encode(paraphrases)
        variance = numpy.var(embeddings, axis=0)
        return variance

    def query_length(self, query):
        doc = self.nlp_syntactic(query)
        return len(doc)

    def query_pos_tags(self, query):
        doc = self.nlp_syntactic(query)
        pos_tags = [token.pos_ for token in doc]
        return pos_tags

    def named_entity_recognition(self, query):
        doc = self.nlp_syntactic(query)
        entities = [(ent.text, ent.label_) for ent in doc.ents]
        return entities

    def numeric_terms(self,query):
        doc = self.nlp_syntactic(query)
        return any(token.like_num for token in doc)
    
    def quotes(self,query):
        doc = self.nlp_syntactic(query)
        return any(token.is_quote for token in doc)
    
    def question_types(self,query):
        doc = self.nlp_syntactic(query)
        return any(token.tag_ in ["WP", "WRB"] for token in doc)
    
    def boolean_operators(self,query):
        doc = self.nlp_syntactic(query)
        return any(token.text.lower() in ["and", "or", "not"] for token in doc)
    
    def perplexity(self, query):
        inputs = self.tokenizer_lm(query, return_tensors="pt")
        with torch.no_grad():
            outputs = self.lm(**inputs, labels=inputs["input_ids"])
            ppl = torch.exp(outputs.loss)
        return ppl.item()

    def vocabulary_richness(self, query):
        doc = self.nlp_syntactic(query)

        tokens = [token.text.lower() for token in doc if token.is_alpha]

        if len(tokens) == 0:
            return 0

        return len(set(tokens)) / len(tokens)

    def nqc_score(self,query):
        pipe = self.retriever >> qpp.NQC()
        return pipe(query)
    
    def svm_score(self,query):
        pipe = self.retriever >> qpp.SVM()
        return pipe(query)


