import torch
import pyterrier as pt
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, pipeline



class NeuralRouter:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("./models/distilbert-router-base")
        self.model = AutoModelForSequenceClassification.from_pretrained("./models/distilbert-router-base")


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
        trainer.save_model("query_routing/routing_model")
    
    def classifier(self):
        return pipeline("text-classification", model="query_routing/routing_model", tokenizer="./models/distilbert-router-base")

    def transformer(self):
        clf = self.classifier()
        return pt.apply.generic(
            lambda df: df.assign(
                route=[p["label"] for p in clf(df["query"].tolist(), truncation=True)]
            )
        )