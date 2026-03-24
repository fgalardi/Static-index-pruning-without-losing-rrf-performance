import pyterrier as pt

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