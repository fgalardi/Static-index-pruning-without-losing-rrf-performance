import pyterrier as pt
from dotenv import load_dotenv
load_dotenv()


class DatasetLoader:
    def __init__(self, corpus_name="irds:msmarco-passage",
                 eval_name="irds:msmarco-passage/trec-dl-2019"):
        
        self.corpus_ds = pt.get_dataset(corpus_name)
        self.eval_ds = pt.get_dataset(eval_name)

    def corpus_iter(self):
        return self.corpus_ds.get_corpus_iter()

    def topics(self):
        return self.eval_ds.get_topics()

    def qrels(self):
        return self.eval_ds.get_qrels()

if not pt.java.started():
    pt.java.init()

corpus = pt.get_dataset("irds:msmarco-passage")
queries_train = pt.get_dataset("irds:msmarco-passage/train")
queries_test1 = pt.get_dataset("irds:msmarco-passage/trec-dl-2019")
queries_test2 = pt.get_dataset("irds:msmarco-passage/trec-dl-2020")
queries_test3 = pt.get_dataset("irds:msmarco-passage-v2/trec-dl-2021")

for _ in corpus.get_corpus_iter():
    pass

queries_train.get_topics()
queries_train.get_qrels()
queries_test1.get_topics()
queries_test1.get_qrels()
queries_test2.get_topics()
queries_test2.get_qrels()
queries_test3.get_topics()
queries_test3.get_qrels()