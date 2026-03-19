"""
Intent Classifier Training Script.
Fine-tunes DistilBERT on the customer support intent dataset.

Run:
    python nlp/train_intent.py
"""

import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import get_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IntentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="weighted")
    acc = accuracy_score(labels, predictions)
    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}


def train(
    data_dir: str = "data",
    model_output_dir: str = "models/intent_classifier",
    base_model: str = "distilbert-base-uncased",
    num_epochs: int = 15,
    batch_size: int = 16,
    max_length: int = 128,
    learning_rate: float = 3e-5,
):
    # Load data
    train_df = pd.read_csv(f"{data_dir}/train.csv")
    val_df = pd.read_csv(f"{data_dir}/val.csv")
    test_df = pd.read_csv(f"{data_dir}/test.csv")

    with open(f"{data_dir}/label_map.json") as f:
        label_map = json.load(f)
    label2id = label_map["label2id"]
    id2label = {int(k): v for k, v in label_map["id2label"].items()}
    num_labels = len(label2id)

    logger.info(f"Training intent classifier | labels={num_labels} | base_model={base_model}")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    # Datasets
    train_dataset = IntentDataset(
        train_df["text"].tolist(), train_df["label"].tolist(), tokenizer, max_length
    )
    val_dataset = IntentDataset(
        val_df["text"].tolist(), val_df["label"].tolist(), tokenizer, max_length
    )
    test_dataset = IntentDataset(
        test_df["text"].tolist(), test_df["label"].tolist(), tokenizer, max_length
    )

    # Model
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    # Training args
    Path(model_output_dir).mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=model_output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_dir=f"{model_output_dir}/logs",
        logging_steps=10,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    logger.info("Starting training...")
    trainer.train()

    # Save final model + tokenizer
    model.save_pretrained(model_output_dir)
    tokenizer.save_pretrained(model_output_dir)
    logger.info(f"Model saved to {model_output_dir}")

    # Final evaluation on test set
    logger.info("Evaluating on test set...")
    preds_output = trainer.predict(test_dataset)
    preds = np.argmax(preds_output.predictions, axis=-1)
    labels = test_df["label"].tolist()
    label_names = [id2label[i] for i in range(num_labels)]

    report = classification_report(labels, preds, target_names=label_names, output_dict=True)
    cm = confusion_matrix(labels, preds)

    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "label_names": label_names,
    }

    with open(f"{model_output_dir}/eval_metrics.json", "w") as f:
        json.dump({k: v for k, v in metrics.items() if k != "confusion_matrix"}, f, indent=2)

    np.save(f"{model_output_dir}/confusion_matrix.npy", cm)

    logger.info(f"Test Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Test F1 (weighted): {metrics['f1_weighted']:.4f}")
    logger.info("\n" + classification_report(labels, preds, target_names=label_names))

    return metrics


if __name__ == "__main__":
    # Generate dataset if not present
    data_path = Path("data/train.csv")
    if not data_path.exists():
        logger.info("Generating dataset...")
        sys.path.insert(0, ".")
        from data.dataset import generate_dataset
        generate_dataset()

    train()
