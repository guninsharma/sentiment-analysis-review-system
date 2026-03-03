Sentiment Analysis Review System

Overview



This project implements a sentiment analysis system for user reviews with an emphasis on correct evaluation, class imbalance handling, and decision behavior under ambiguity.



Rather than focusing on model complexity or headline accuracy, the goal was to build a system whose predictions are interpretable, defensible, and aligned with real-world review data.



Problem Context



User review datasets are typically heavily skewed toward positive sentiment. In early experiments, overall accuracy appeared strong, but negative reviews were not handled well. This exposed a common issue in classification tasks: accuracy can be misleading under class imbalance.



Additionally, default probability thresholds led to overconfident predictions on ambiguous or weakly negative text.



This project focuses on addressing those issues through evaluation and system design.



Approach



Text representation: TF-IDF with unigrams and bigrams



Model: Logistic Regression



Imbalance handling: SMOTE applied only to the training set



Evaluation metric: Negative-class F1 score



Threshold tuning: Empirically selected using validation data



Inference layer: Neutral sentiment band to handle ambiguity



Deployment: FastAPI service with transparent outputs



Preprocessing is shared between training and inference to avoid train–serve mismatch.



Handling Class Imbalance



The dataset is strongly imbalanced toward positive reviews. To address this:



SMOTE was applied to oversample the minority class during training.



Accuracy was deprioritized as a primary metric.



Model tuning focused on negative-class F1 score.



This ensured improvements reflected better handling of negative sentiment rather than reinforcing the dominant class.



\## Evaluation Summary



| Setup                    | Accuracy | Negative F1 | Key takeaway                                      |

|--------------------------|----------|-------------|---------------------------------------------------|

| Naive baseline           | ~0.90    | very low    | Accuracy misleading under heavy class imbalance   |

| Eval-aware (0.5 thresh)  | ~0.89    | ~0.54       | Negative performance exposed using proper metrics |

| Final system (tuned)     | ~0.89    | ~0.55       | Threshold validated; ambiguity handled explicitly |



Accuracy remained stable across iterations. Later changes focused on reducing confident misclassification and improving interpretability rather than increasing headline metrics.



Decision Drivers



A neutral sentiment band was introduced at inference time:



Below 0.40: negative



Above 0.60: positive



Between 0.40 and 0.60: neutral



This prevents forcing binary decisions on genuinely ambiguous reviews and makes uncertainty explicit.



Known Limitations



The model uses a bag-of-words representation and therefore struggles with sarcasm, long-range dependencies, and nuanced contextual sentiment. These limitations are acknowledged and motivate future exploration of sequence-based or transformer models.



How to Run



Train the model:



python src/train.py



Start the API:



uvicorn api.app:app --reload



API documentation is available at:



http://127.0.0.1:8000/docs

