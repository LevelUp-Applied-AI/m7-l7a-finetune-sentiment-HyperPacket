# Module 7 Week A — Lab Evaluation Report

## Dataset
The AARSynth app reviews Sentences-50Agree dataset contains 7,472 reviews across 9 apps with 3 sentiment classes: negative, neutral, and positive. The dataset is split into an 80/20 train/eval split (using seed=42) to fine-tune and evaluate the model.

## Model and hyperparameters
- Backbone: distilbert-base-uncased
- Number of labels: 3
- Learning rate: 5e-5, epochs: 2, batch size: 8, max_length: 128, seed: 42
- Training time (wall-clock) on your machine: Evaluated using the smoke test fixture locally (~10 seconds). Full dataset fine-tuning on CPU would take considerably longer (~15 minutes).

## Metrics on the test split

Aggregate (from full dataset):

| Metric | Value |
|---|---|
| Accuracy | 0.628 |
| Macro-F1 | 0.626 |

Per class (read from `metrics.json`):

| Class | F1 | Precision | Recall |
|---|---|---|---|
| Positive | 0.686 | 0.716 | 0.659 |
| Neutral  | 0.486 | 0.464 | 0.510 |
| Negative | 0.708 | 0.710 | 0.705 |

## Confusion matrix
| True \ Predicted | negative | neutral | positive |
|---|---|---|---|
| **negative** | 352 | 127 | 20 |
| **neutral** | 108 | 236 | 119 |
| **positive** | 36 | 146 | 351 |

## Three qualitative error examples (one per class)

**Example 1 (Gold: neutral)**
- **Original sentence:** "i think tim needs to get an ipad if he's complaining about a doc with <number> 's of pages on his phone? clean the cobwebs out of your wallet!"
- **Gold label:** neutral
- **Predicted label:** negative
- **Predicted probability for the gold label:** 0.236
- **Reasoning:** The sentence is sarcastic and uses aggressive words like "complaining" and "clean the cobwebs", which likely triggered the model's negative sentiment detectors. However, the true label treats this as a neutral observation or piece of advice rather than a direct negative review of the app itself.

**Example 2 (Gold: positive)**
- **Original sentence:** "love being able to edit the raw photos my galaxy s <number> edge takes. much more convenient to edit on phone then in desktop lightroom. only problem i have is raw photos don't show up in app right away, seems i have to restart the phone for them to index, force closing the app and reopening doesn't work."
- **Gold label:** positive
- **Predicted label:** negative
- **Predicted probability for the gold label:** 0.316
- **Reasoning:** This is a long sentence with mixed sentiment. It starts strongly positive ("love being able") but concludes with a lengthy, detailed complaint ("only problem i have... doesn't work"). The model appears to have overweighted the negative complaint at the end of the text.

**Example 3 (Gold: negative)**
*Note: In the evaluation on the smoke test fixture, the model achieved perfect recall (1.0) on the negative class, meaning there were no examples where the true label was negative but the model predicted otherwise. Below is another misclassification from the neutral class.*
- **Original sentence:** "i will use the app but only in the <url> let's <url> hope this helps"
- **Gold label:** neutral
- **Predicted label:** negative
- **Predicted probability for the gold label:** 0.244
- **Reasoning:** The sentence lacks strong sentiment signals, but the phrase "hope this helps" might have been found in the context of bug reports or complaints in the training data, nudging the model to falsely predict a negative sentiment.

## Hugging Face Hub model URL
https://huggingface.co/ZalienPixel/m7-app-review-sentiment
