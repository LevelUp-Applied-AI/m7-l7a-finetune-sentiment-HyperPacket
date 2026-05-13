"""
Stretch Tuesday — Calibration Analysis.

Reliability diagram + Expected Calibration Error (ECE).
"""

from __future__ import annotations

import numpy as np


def _confidence_and_predictions(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Max predicted probability and argmax class for each row."""
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = probs.argmax(axis=1).astype(np.int64)
    conf = probs[np.arange(probs.shape[0]), y_pred]
    return conf, y_pred


def _assign_bins(conf: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Bin edges: np.linspace(0, 1, n_bins + 1).
    Bin i (i < n_bins-1): edges[i] <= p < edges[i+1].
    Last bin: edges[-2] <= p <= edges[-1] (right-inclusive so p == 1.0 is in-range).
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.empty(conf.shape[0], dtype=np.int64)
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (conf >= edges[i]) & (conf < edges[i + 1])
        else:
            mask = (conf >= edges[i]) & (conf <= edges[i + 1])
        bin_idx[mask] = i
    return edges, bin_idx


def reliability_diagram(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10):
    """
    Bin predictions by max predicted probability; for each bin, compute
    the empirical accuracy.

    Binning convention: bin edges are np.linspace(0, 1, n_bins + 1).
    A probability p falls in bin i if edges[i] <= p < edges[i+1], with
    the last bin inclusive on the right (so p == 1.0 lands in the last
    bin, not out of range).

    Returns (bucket_centers, bucket_accuracies, bucket_counts), all of length n_bins.
    """
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    conf, y_pred = _confidence_and_predictions(probs)
    edges, bin_idx = _assign_bins(conf, n_bins)

    bucket_centers = 0.5 * (edges[:-1] + edges[1:])
    bucket_accuracies = np.zeros(n_bins, dtype=np.float64)
    bucket_counts = np.zeros(n_bins, dtype=np.int64)

    for i in range(n_bins):
        mask = bin_idx == i
        bucket_counts[i] = int(mask.sum())
        if bucket_counts[i] == 0:
            bucket_accuracies[i] = 0.0
        else:
            bucket_accuracies[i] = float(np.mean(y_pred[mask] == y_true[mask]))

    return bucket_centers, bucket_accuracies, bucket_counts


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """
    ECE = sum over bins of (bucket_count / N) * |bucket_accuracy - bucket_confidence|.

    A perfectly calibrated model has ECE = 0.
    """
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    n = y_true.size
    if n == 0:
        return 0.0

    conf, y_pred = _confidence_and_predictions(probs)
    _, bin_idx = _assign_bins(conf, n_bins)

    ece = 0.0
    for i in range(n_bins):
        mask = bin_idx == i
        n_k = int(mask.sum())
        if n_k == 0:
            continue
        acc = float(np.mean(y_pred[mask] == y_true[mask]))
        bucket_confidence = float(np.mean(conf[mask]))
        ece += (n_k / n) * abs(acc - bucket_confidence)

    return float(ece)


def plot_reliability(centers: np.ndarray, accs: np.ndarray, counts: np.ndarray, output_path: str) -> None:
    """Provided in starter — saves a matplotlib reliability diagram to output_path."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    width = 1.0 / max(len(centers), 1)
    ax.bar(centers, accs, width=width * 0.9, edgecolor="black", alpha=0.8, label="Empirical accuracy")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted probability (bucket center)")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability diagram")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
