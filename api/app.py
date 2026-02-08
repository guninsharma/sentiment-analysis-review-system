from fastapi import FastAPI
from pydantic import BaseModel

from src.inference import SentimentPredictor

app = FastAPI(title="Sentiment Analysis API")


predictor = SentimentPredictor(
    model_path="artifacts/model_v1.pkl",
    vectorizer_path="artifacts/vectorizer_v1.pkl"
)

class ReviewRequest(BaseModel):
    text: str


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_sentiment(request: ReviewRequest):
    return predictor.predict(request.text)
