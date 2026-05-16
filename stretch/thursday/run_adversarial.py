"""
Stretch Thursday — Adversarial Evaluation.

Load a fine-tuned classifier, run it against adversarial_set.csv, and write
results.csv. Read label names from model.config.id2label — do not hard-code.
"""

import os

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_model(model_path: str = "model"):
    """Load model and tokenizer from a local path or HF Hub id. Default: 'model'."""
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model.eval()
    return model, tokenizer


def run_against_set(adv_csv_path: str, model, tokenizer) -> pd.DataFrame:
    """
    Run the model on every row of adv_csv_path. Return a DataFrame with all
    original columns plus predicted_label, predicted_probability, correct.

    Label names are read from model.config.id2label — works for both the
    3-class local checkpoint and the binary CI substitute.
    """
    df = pd.read_csv(adv_csv_path)
    id2label = model.config.id2label

    # Normalise id2label keys to ints (HF sometimes stores them as strings).
    id2label = {int(k): v for k, v in id2label.items()}

    predicted_labels = []
    predicted_probs = []

    with torch.no_grad():
        for text in df["text"]:
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=128,
            )
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze()
            pred_idx = int(torch.argmax(probs).item())
            predicted_labels.append(id2label[pred_idx])
            predicted_probs.append(float(probs[pred_idx].item()))

    df["predicted_label"] = predicted_labels
    df["predicted_probability"] = predicted_probs

    # Compare case-insensitively; SST-2 uses uppercased label strings.
    df["correct"] = df.apply(
        lambda row: row["predicted_label"].lower() == row["expected_label"].lower(),
        axis=1,
    )
    return df


def main() -> None:
    """Orchestrate; write results.csv."""
    model_path = os.environ.get("MODEL_PATH", "model")
    adv_csv = os.environ.get("ADVERSARIAL_CSV", "adversarial_set.csv")
    out_csv = os.environ.get("RESULTS_CSV", "results.csv")

    model, tokenizer = load_model(model_path)
    df = run_against_set(adv_csv, model, tokenizer)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} with {len(df)} rows")

    summary = (
        df.groupby("hypothesis_category")["correct"]
        .agg(correct="sum", total="count")
        .assign(accuracy=lambda x: x["correct"] / x["total"])
    )
    print("\nPer-hypothesis accuracy:")
    print(summary.to_string())
    overall = df["correct"].mean()
    print(f"\nOverall accuracy: {overall:.2%} ({int(df['correct'].sum())}/{len(df)})")


if __name__ == "__main__":
    main()
