import torch
import pyterrier as pt
import numpy as np
import evaluate
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, pipeline, DataCollatorWithPadding
from sklearn.metrics import classification_report, confusion_matrix

id2label = {0: "bm25", 1: "semantic"}
label2id = {"bm25": 0, "semantic": 1}

accuracy = evaluate.load("accuracy")
f1 = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    return {
                "accuracy": accuracy.compute(predictions=preds, references=labels)["accuracy"],
                "f1": f1.compute(predictions=preds, references=labels, average="weighted")["f1"],
            }


class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")

        outputs = model(**inputs)
        logits = outputs.logits

        weights = torch.tensor(
            [1.0, 320000 / 192000],
            device=logits.device
        )

        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

        loss = loss_fn(logits, labels)

        return (loss, outputs) if return_outputs else loss



class NeuralRouter:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("./distilbert-router-base")
        self.model = AutoModelForSequenceClassification.from_pretrained("./distilbert-router-base")
        self.data_collator = DataCollatorWithPadding(
            tokenizer=self.tokenizer
        )


    def train(self,train_dataset,eval_dataset):
        for param in self.model.distilbert.parameters():
            param.requires_grad = True

        #for param in self.model.distilbert.transformer.layer[-1].parameters():
            #param.requires_grad = True


        training_args = TrainingArguments(
            output_dir="query_routing/routing_model",
            learning_rate=1e-5,   # spesso più alto se alleni solo la head
            #lr_scheduler_type="cosine",
            #warmup_ratio=0.05,
            per_device_train_batch_size=64,
            per_device_eval_batch_size=128,
            num_train_epochs=2,
            weight_decay=0.01,
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_steps=200,
            fp16=True,
            metric_for_best_model="accuracy",
            load_best_model_at_end=True,
            push_to_hub=False,    
        )

        trainer = WeightedTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=self.tokenizer,
            data_collator=self.data_collator,
            compute_metrics=compute_metrics,
        )

        trainer.train()
        trainer.save_model("./routing_model_neural")
        return trainer
    
    def classifier(self):
        return pipeline("text-classification", model="./routing_model_neural", tokenizer=self.tokenizer)

    def transformer(self):
        clf = self.classifier()
        return pt.apply.generic(
            lambda df: df.assign(
                route=[p["label"] for p in clf(df["query"].tolist(), truncation=True)]
            )
        )

def main():
    router = NeuralRouter()
    
    train_dataset = Dataset.from_parquet("./labeled_queries.parquet").remove_columns(["qid"]).rename_column("label", "labels").map(lambda x: {"labels": label2id[x["labels"]]}).map(
        lambda batch: router.tokenizer(
            batch["query"],
            truncation=True
        ),
        batched=True
    )
    



    eval_dataset = Dataset.from_parquet("./labeled_queries_dev.parquet").remove_columns(["qid"]).rename_column("label", "labels").map(
        lambda x: {"labels": label2id[x["labels"]]}
    ).map(
        lambda batch: router.tokenizer(
            batch["query"],
            truncation=True
        ),
        batched=True
    )
    trainer = router.train(train_dataset, eval_dataset)
    
    pred = trainer.predict(eval_dataset)

    y_pred = np.argmax(pred.predictions, axis=-1)
    y_true = pred.label_ids

    print(confusion_matrix(y_true, y_pred))

    print(
    classification_report(
        y_true,
        y_pred,
        target_names=["bm25", "semantic"]
        )
    )


if __name__ == "__main__":
    main()
