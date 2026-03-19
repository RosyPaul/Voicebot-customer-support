"""
Evaluation & Visualization Script.
Generates confusion matrix, performance plots, and WER evaluation report.

Run:
    python evaluation/evaluate.py
"""

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("evaluation/plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_confusion_matrix(model_dir: str = "models/intent_classifier"):
    """Load saved confusion matrix and plot it."""
    cm_path = Path(model_dir) / "confusion_matrix.npy"
    metrics_path = Path(model_dir) / "eval_metrics.json"

    if not cm_path.exists():
        logger.warning("No confusion matrix found. Run training first.")
        return

    cm = np.load(str(cm_path))
    with open(metrics_path) as f:
        metrics = json.load(f)

    label_names = metrics.get("label_names", [str(i) for i in range(len(cm))])
    short_labels = [l.replace("_", "\n") for l in label_names]

    # Normalize
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Raw counts
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=short_labels, yticklabels=short_labels, ax=axes[0]
    )
    axes[0].set_title("Confusion Matrix (Counts)", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Predicted Label", fontsize=12)
    axes[0].set_ylabel("True Label", fontsize=12)
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].tick_params(axis="y", rotation=0)

    # Normalized
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="YlOrRd",
        xticklabels=short_labels, yticklabels=short_labels, ax=axes[1]
    )
    axes[1].set_title("Confusion Matrix (Normalized)", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Predicted Label", fontsize=12)
    axes[1].set_ylabel("True Label", fontsize=12)
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].tick_params(axis="y", rotation=0)

    plt.suptitle(
        f"Intent Classifier — Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1_weighted']:.4f}",
        fontsize=15, fontweight="bold", y=1.01
    )
    plt.tight_layout()

    out_path = OUTPUT_DIR / "confusion_matrix.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrix saved to {out_path}")


def plot_per_class_metrics(model_dir: str = "models/intent_classifier"):
    """Bar chart of per-class precision, recall, F1."""
    metrics_path = Path(model_dir) / "eval_metrics.json"
    if not metrics_path.exists():
        return

    with open(metrics_path) as f:
        metrics = json.load(f)

    report = metrics.get("classification_report", {})
    classes = [k for k in report if k not in ("accuracy", "macro avg", "weighted avg")]

    if not classes:
        return

    prec = [report[c]["precision"] for c in classes]
    rec = [report[c]["recall"] for c in classes]
    f1 = [report[c]["f1-score"] for c in classes]

    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width, prec, width, label="Precision", color="#4CAF50", alpha=0.85)
    ax.bar(x, rec, width, label="Recall", color="#2196F3", alpha=0.85)
    ax.bar(x + width, f1, width, label="F1-Score", color="#FF9800", alpha=0.85)

    ax.set_xlabel("Intent Class", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Per-Class Precision, Recall, F1", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in classes], fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.4)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "per_class_metrics.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Per-class metrics saved to {out_path}")


def print_summary(model_dir: str = "models/intent_classifier"):
    """Print evaluation summary to console."""
    metrics_path = Path(model_dir) / "eval_metrics.json"
    if not metrics_path.exists():
        print("No metrics found. Run training first.")
        return

    with open(metrics_path) as f:
        metrics = json.load(f)

    print("\n" + "="*60)
    print("  INTENT CLASSIFIER EVALUATION SUMMARY")
    print("="*60)
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  F1 (wt.)  : {metrics['f1_weighted']:.4f}")
    print("="*60)

    report = metrics.get("classification_report", {})
    classes = [k for k in report if k not in ("accuracy", "macro avg", "weighted avg")]
    print(f"\n{'Class':<30} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("-"*65)
    for c in classes:
        r = report[c]
        print(f"  {c:<28} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1-score']:>10.4f} {int(r['support']):>10}")
    print("-"*65)
    wa = report.get("weighted avg", {})
    print(f"  {'weighted avg':<28} {wa.get('precision',0):>10.4f} {wa.get('recall',0):>10.4f} {wa.get('f1-score',0):>10.4f}")
    print()


if __name__ == "__main__":
    plot_confusion_matrix()
    plot_per_class_metrics()
    print_summary()
    print(f"Plots saved to {OUTPUT_DIR}")
