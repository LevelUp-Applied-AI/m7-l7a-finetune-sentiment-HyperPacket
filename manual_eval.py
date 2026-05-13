"""
Stretch Tuesday — Manual Evaluation Harness.

Implement these without using Trainer.predict, sklearn metrics helpers, or
Hugging Face evaluate. The goal is to make the math explicit.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from datasets import Dataset


def manual_predict(model, tokenizer, texts: list[str], batch_size: int = 8):
    """
    Manual PyTorch inference. No Trainer.predict.

    Returns (preds, probs):
      preds: shape (N,), int class indices
      probs: shape (N, num_classes), probabilities (post-softmax)
    """
    model.eval()
    device = next(model.parameters()).device
    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                max_length=128,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            batch_probs = torch.softmax(logits, dim=-1).cpu().numpy()
            batch_preds = batch_probs.argmax(axis=-1).astype(np.int64)
            all_probs.append(batch_probs)
            all_preds.append(batch_preds)

    if not all_probs:
        num_classes = model.config.num_labels
        return np.zeros((0,), dtype=np.int64), np.zeros((0, num_classes), dtype=np.float64)

    probs = np.concatenate(all_probs, axis=0)
    preds = np.concatenate(all_preds, axis=0)
    return preds, probs


def compute_classification_report_from_arrays(y_true, y_pred) -> dict:
    """
    Compute accuracy, per-class precision/recall/F1, and macro-F1 using
    only numpy. No sklearn metric helpers, no Hugging Face evaluate.

    Returns: {
      "accuracy": float,
      "macro_f1": float,
      "per_class": {label_index: {"precision": ..., "recall": ..., "f1": ...}, ...},
    }
    """
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    n = y_true.size
    if n == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "per_class": {}}

    labels = np.unique(np.concatenate([y_true, y_pred]))
    per_class: dict[int, dict[str, float]] = {}
    f1_scores: list[float] = []

    for c in labels:
        c = int(c)
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))

        denom_p = tp + fp
        precision = float(tp / denom_p) if denom_p > 0 else 0.0

        denom_r = tp + fn
        recall = float(tp / denom_r) if denom_r > 0 else 0.0

        if precision + recall > 0.0:
            f1 = 2.0 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        per_class[c] = {"precision": precision, "recall": recall, "f1": float(f1)}
        f1_scores.append(float(f1))

    accuracy = float(np.sum(y_true == y_pred) / n)
    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }


def _load_eval_texts_and_labels(data_path: str | None = None):
    """
    Same 80/20 split as lab.py default (seed=42); return held-out test texts and labels.

    Does not import lab so this stretch runs even when lab.py is still a template.
    """
    path = data_path or os.environ.get("DATA_PATH", "data/app_reviews_train.csv")
    df = pd.read_csv(path)
    ds = Dataset.from_pandas(df, preserve_index=False)
    split = ds.train_test_split(test_size=0.2, seed=42)
    texts = list(split["test"]["text"])
    y_true = np.asarray(split["test"]["label"], dtype=np.int64)
    return texts, y_true


def main() -> None:
    """Load local fine-tuned model, run manual eval + calibration artifacts."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from calibration import (
        expected_calibration_error,
        plot_reliability,
        reliability_diagram,
    )

    repo_root = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(repo_root, "model")
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(
            f"Expected fine-tuned weights at {model_dir!r}. Train with python lab.py first."
        )

    texts, y_true = _load_eval_texts_and_labels()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    preds, probs = manual_predict(model, tokenizer, texts, batch_size=8)
    report = compute_classification_report_from_arrays(y_true, preds)

    print("Manual classification report (numpy-only):")
    print(f"  accuracy:  {report['accuracy']:.4f}")
    print(f"  macro_f1:  {report['macro_f1']:.4f}")
    for idx in sorted(report["per_class"]):
        pc = report["per_class"][idx]
        print(f"  class {idx}: P={pc['precision']:.4f} R={pc['recall']:.4f} F1={pc['f1']:.4f}")

    centers, accs, counts = reliability_diagram(probs, y_true, n_bins=10)
    ece = expected_calibration_error(probs, y_true, n_bins=10)
    print(f"\nECE (n_bins=10): {ece:.4f}")

    fig_dir = os.path.join(repo_root, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    out_png = os.path.join(fig_dir, "reliability-diagram.png")
    plot_reliability(centers, accs, counts, out_png)
    print(f"Saved reliability diagram to {out_png}")


if __name__ == "__main__":
    main()
