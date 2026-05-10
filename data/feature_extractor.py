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
        self.paraphrase_pipeline = pipeline("text2text-generation", model="./models/t5_paraphrase", tokenizer="./models/t5_paraphrase")#se voglio usare la pipeline
        #embedding model
        self.embedding_model = SentenceTransformer("./models/all-MiniLM-L6-v2")
        #language model
        self.tokenizer_lm = AutoTokenizer.from_pretrained("./models/gpt2")
        self.lm = AutoModelForCausalLM.from_pretrained("./models/gpt2")
        self.retriever = BM25Retriever().retriever()

        
    def paraphrase(self, sentence):
        text = "paraphrase: " + sentence + " </s>"

        outputs = self.paraphrase_pipeline(
            text,
            max_length=256,
            do_sample=True,
            top_k=120,
            top_p=0.95,
            num_return_sequences=5
        )

        paraphrases = [out["generated_text"] for out in outputs]
        return paraphrases

    def process_query(self, query):
        return self.nlp_syntactic(query)

    def query_embedding_norm(self, query):
        query_embedding = self.embedding_model.encode(query)
        norm = numpy.linalg.norm(query_embedding)
        return norm

    def query_embedding_variance(self,paraphrases):
        embeddings = self.embedding_model.encode(paraphrases)
        variance = numpy.var(embeddings, axis=0)
        return variance

    def query_length(self, doc):
        return len(doc)

    def query_pos_tags(self, doc):
        pos_tags = [token.pos_ for token in doc]
        return pos_tags

    def named_entity_recognition(self, doc):
        entities = [(ent.text, ent.label_) for ent in doc.ents]
        return entities

    def numeric_terms(self, doc):
        return any(token.like_num for token in doc)
    
    def quotes(self, doc):
        return any(token.is_quote for token in doc)
    
    def question_types(self, doc):
        return any(token.tag_ in ["WP", "WRB"] for token in doc)
    
    def boolean_operators(self, doc):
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
        return pipe.search(query)
    
    def svm_score(self,query):
        pipe = self.retriever >> qpp.SVM()
        return pipe.search(query)

    
    def features(self, queries_df):
        rows = []

        for _, row in queries_df.iterrows():
            qid = row["qid"]
            query = row["query"]
            label = row["label"]

            doc = self.process_query(query)
            paraphrases = self.paraphrase(query)

            feat = {
                "qid": qid,
                "query": query,
                "query_length": self.query_length(doc),
                "pos_tags": self.query_pos_tags(doc),
                "named_entities": self.named_entity_recognition(doc),
                "numeric_terms": self.numeric_terms(doc),
                "quotes": self.quotes(doc),
                "question_types": self.question_types(doc),
                "boolean_operators": self.boolean_operators(doc),
                "perplexity": self.perplexity(query),
                "vocabulary_richness": self.vocabulary_richness(query),
                "embedding_norm": self.query_embedding_norm(query),
                "embedding_variance": self.query_embedding_variance(paraphrases),
                "nqc_score": self.nqc_score(query),
                "svm_score": self.svm_score(query),
                "label": label
                }

            rows.append(feat)

        return pd.DataFrame(rows)


