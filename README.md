# Sentiment Analysis Review System

A sentiment analysis pipeline for user reviews, built around **correct evaluation** and **real-world deployment** — not headline accuracy.

---

## Overview

User review datasets are almost always skewed positive. That means a naive classifier can hit 90% accuracy while completely failing on negative reviews. This project was built to address that directly — through proper imbalance handling, threshold tuning, and an inference layer that admits uncertainty instead of forcing binary decisions.

---

## Approach

| Component | Choice |
|---|---|
| Text representation | TF-IDF (unigrams + bigrams) |
| Model | Logistic Regression |
| Imbalance handling | SMOTE (training set only) |
| Primary metric | Negative-class F1 |
| Threshold selection | Empirical tuning on validation data |
| Deployment | FastAPI |

Preprocessing is shared between training and inference to eliminate train–serve skew.

---

## Handling Class Imbalance

The dataset is heavily skewed toward positive reviews. Naive accuracy hides this — a model can score ~90% while almost never catching a negative review.

To fix this:
- SMOTE was applied to oversample the minority class during training
- Accuracy was deprioritized as a primary metric
- All tuning decisions were driven by **negative-class F1**

---

## Evaluation Summary

| Setup | Accuracy | Negative F1 | Notes |
|---|---|---|---|
| Naive baseline | ~0.90 | very low | Accuracy misleading under class imbalance |
| Post-SMOTE (0.5 threshold) | ~0.89 | ~0.54 | Minority-class performance meaningfully recovered |
| Final system (tuned threshold) | ~0.89 | ~0.55 | Ambiguity handled explicitly; confident misclassifications reduced |

Accuracy stayed stable throughout. Improvements were in how the model handles edge cases and ambiguous inputs — not in the headline number.

---

## Neutral Band

At inference time, predictions are bucketed into three zones instead of forcing a binary output:

```
< 0.40   →  Negative
0.40–0.60 →  Neutral
> 0.60   →  Positive
```

This makes uncertainty explicit and prevents the model from confidently mislabeling weakly-negative or mixed-sentiment reviews.

---

## Limitations

The model uses a bag-of-words representation. It does not handle sarcasm, long-range dependencies, or nuanced contextual sentiment. These are known gaps and motivate future exploration with sequence-based or transformer models.

---

## Usage

**Train the model:**
```bash
python src/train.py
```

**Start the API:**
```bash
uvicorn api.app:app --reload
```

Once running, visit http://127.0.0.1:8000/docs for interactive API docs.
