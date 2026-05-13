# Calibration Analysis

Fine-tuned DistilBERT (3-class app-review sentiment), held-out **test split** from `data/app_reviews_train.csv` with `test_size=0.2` and `seed=42` (same convention as `lab.py`). Metrics and diagram produced by `python manual_eval.py` (manual softmax inference, no `Trainer.predict`).

## Reliability diagram interpretation

The saved diagram (`figures/reliability-diagram.png`) places **bucket centers** on the horizontal axis (midpoints of `[0, 0.1), …, [0.9, 1.0]]`) and **empirical accuracy** (fraction of predictions in that bin whose argmax label matches the gold label) on the vertical axis. The dashed diagonal is perfect calibration: in each bin, average confidence would equal accuracy.

Most mass sits between **0.4 and 1.0** confidence; the first three bins are empty on this run. Notable buckets:

- **[0.5, 0.6)**: mean confidence about **0.55**, empirical accuracy **0.44** (233 examples). Accuracy sits clearly **below** the diagonal — the model is **over-confident** in this band.
- **[0.6, 0.7)**: mean confidence **0.65**, accuracy **0.52** (265 examples) — again **over-confident**.
- **[0.7, 0.8)**: mean confidence **0.75**, accuracy **0.58** (255 examples). Stated confidence in the high-70% range is not matched by a ~75% hit rate; this is the **largest** under-performance vs. mean confidence among well-populated bins.
- **[0.8, 0.9)**: mean confidence **0.85**, accuracy **0.71** (282 examples) — still over-confident, but the gap narrows as predictions become more peaked.
- **[0.9, 1.0]**: mean confidence **0.94**, accuracy **0.87** (356 examples). The model is **closer** to the diagonal here, but remains slightly **over-confident** (probability mass near 1 is still a bit higher than the realized accuracy).

The **[0.3, 0.4)** bin has only **5** examples (accuracy **0.20**, mean confidence **0.39**); it is not stable enough for strong claims, but it hints the few very low-confidence calls are also poorly calibrated.

## Expected Calibration Error

**ECE ≈ 0.118** (10 equal-width bins on max predicted probability, implementation in `calibration.py`).

ECE is a weighted average of |accuracy − mean confidence| across bins, so it summarizes how far the model’s **stated** probabilities are from **observed** correctness. An ECE of **0** would mean reliability diagram bars lie on the diagonal. **~0.12** on a 0–1 scale indicates **meaningful miscalibration**: treating softmax outputs as well-calibrated “probabilities of being correct” would **overstate** trust, especially in the mid-confidence range where most examples fall. For production, raw scores should not be read as calibrated event probabilities without post-hoc adjustment or guardrails.

## A specific calibration pattern

**Mid-range over-confidence** is the dominant pattern: from roughly **0.5–0.8** max predicted probability, empirical accuracy **trails** mean confidence by **~10–17 percentage points**. That pattern is common after **standard cross-entropy fine-tuning**: the objective rewards sharp, correct logits on the training distribution, but the final layer is not trained to match **frequency** calibration on held-out data. DistilBERT also tends to produce **decisive** logits on in-domain app-review language, so many examples land in 0.6–0.8 confidence even when the true class is ambiguous (e.g., **neutral** vs. weak **positive**/**negative**), which inflates confidence without a matching accuracy gain. The **neutral** class (often linguistically fuzzy) contributes to errors that still carry moderately high softmax mass on the wrong class.

## A proposed engineering action

Deploy **temperature scaling** (or vector scaling) on the validation split: fit a single scalar **T > 0** so that `softmax(logits / T)` minimizes negative log-likelihood on held-out labels, then apply **T** at inference. That is a small, cheap post-processing step that typically **pulls mid- and high-confidence mass** toward better alignment with empirical accuracy, directly targeting the gaps seen in the **0.5–0.8** bins. Complement that with an **abstention rule** for operational risk: e.g. defer to human review when max probability **< 0.6** or margin between top-1 and top-2 **< 0.15**, where the diagram shows accuracy is still well below confidence.
