from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI(title="Fraud Detection API")

model = joblib.load("models/fraud_detector.pkl")

@app.get("/")
def home():
    return {"message": "Credit Card Fraud Detection API"}

@app.post("/predict")
def predict(transaction: dict):
    df = pd.DataFrame([transaction])
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return {
        "fraud_prediction": int(prediction),
        "fraud_probability": float(probability)
    }