import pandas as pd
import pickle
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from preprocessing import preprocess_text

DATA_PATH = "data/amazon_alexa.csv"
MODEL_PATH = "artifacts/model_v1.pkl"
VECTORIZER_PATH = "artifacts/vectorizer_v1.pkl"


def main():
    df = pd.read_csv(DATA_PATH)

    df["verified reviews"] = df["verified reviews"].astype(str)
    df["clean_text"] = df["verified reviews"].apply(preprocess_text)

    X = df["clean_text"]
    y = df["feedback"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(
        X_train_vec, y_train
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_resampled, y_train_resampled)

    y_pred = model.predict(X_test_vec)
    print(classification_report(y_test, y_pred))

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)

    print("Training complete. Artifacts saved.")

    from sklearn.metrics import f1_score
    import numpy as np

    # Get probability predictions for POSITIVE class
    y_probs = model.predict_proba(X_test_vec)[:, 1]

    thresholds = np.arange(0.1, 0.9, 0.05)

    best_threshold = 0.5
    best_f1 = 0

    print("\nThreshold tuning results:")

    for threshold in thresholds:
        y_pred_thresh = (y_probs >= threshold).astype(int)
        f1 = f1_score(y_test, y_pred_thresh, pos_label=0)
    
        print(f"Threshold: {threshold:.2f} | F1-score: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    print("\nBest threshold found:")
    print("Threshold:", best_threshold)
    print("F1-score:", best_f1)
    import matplotlib.pyplot as plt
    threshold_list = []
    f1_list = []
    for threshold in thresholds: 
        y_pred_thresh = (y_probs >= threshold).astype(int)
        f1 = f1_score(y_test, y_pred_thresh, pos_label=0)

        threshold_list.append(threshold)
        f1_list.append(f1)
    plt.figure()
    plt.plot(threshold_list, f1_list)
    plt.xlabel("Threshold")
    plt.ylabel("F1-score (Negative Class)")
    plt.title("F1-score vs Threshold")
    plt.show()


if __name__ == "__main__":
    main()
