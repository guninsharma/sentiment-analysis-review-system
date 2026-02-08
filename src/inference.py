import pickle
from src.preprocessing import preprocess_text


NEG_THRESHOLD = 0.40
POS_THRESHOLD = 0.60


class SentimentPredictor:
    def __init__(self, model_path, vectorizer_path):
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(vectorizer_path, "rb") as f:
            self.vectorizer = pickle.load(f)

    def predict(self, text: str):
        cleaned = preprocess_text(text)
        vec = self.vectorizer.transform([cleaned])

        prob = self.model.predict_proba(vec)[0][1]

        if prob < NEG_THRESHOLD:
            label = "negative"
            reason = "Probability below negative threshold"
        elif prob > POS_THRESHOLD:
            label = "positive"
            reason = "Probability above positive threshold"
        else:
            label = "neutral"
            reason = "Probability lies in neutral range"

        return {
            "label": label,
            "positive_probability": round(float(prob), 4),
            "decision": {
                "thresholds": {
                    "negative": f"< {NEG_THRESHOLD}",
                    "neutral": f"{NEG_THRESHOLD} – {POS_THRESHOLD}",
                    "positive": f"> {POS_THRESHOLD}"
                },
                "reason": reason
            }
        }
