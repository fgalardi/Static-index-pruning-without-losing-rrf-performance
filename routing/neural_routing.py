import torch
import pyterrier as pt
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, pipeline



class NeuralRouter:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")
        id2label = {0: "bm25", 1: "semantic"}
        label2id = {"bm25": 0, "semantic": 1}
        self.model = AutoModelForSequenceClassification.from_pretrained("distilbert/distilbert-base-uncased", num_labels=2, id2label=id2label, label2id=label2id)


    def train(self,train_dataset,eval_dataset):
        for param in self.model.distilbert.parameters():
            param.requires_grad = False


        training_args = TrainingArguments(
            output_dir="query_routing/routing_model",
            learning_rate=1e-3,   # spesso più alto se alleni solo la head
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            num_train_epochs=2,
            weight_decay=0.01,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            push_to_hub=False,    
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
        )

        trainer.train()
    
    def classifier(self):
        return pipeline("query_routing", model="query_routing/routing_model")

    def neuralRouter_transformer(self):
        clf = self.classifier()
        return pt.apply.generic(
            lambda df: df.assign(
                route=[p["label"] for p in clf(df["query"].tolist(), truncation=True)]
            )
        )