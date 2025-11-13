from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import pickle
import os

# -----------------------------
# 🚀 FastAPI App Init
# -----------------------------
app = FastAPI(
    title="💳 Credit Card Fraud Detection API",
    description="Predict if a transaction is fraudulent or genuine",
    version="1.0.0"
)

# -----------------------------
# 📦 Load Model and Scaler
# -----------------------------
MODEL_PATH = "artifacts/fraud_detection_model.pkl"
SCALER_PATH = "artifacts/scaler.pkl"

if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    raise RuntimeError("❌ Model or Scaler not found in 'artifacts/' folder!")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

print("✅ Model and Scaler loaded successfully!")


# -----------------------------
# 📊 Input Schema (Pydantic)
# -----------------------------
class Transaction(BaseModel):
    amount: float
    merchant: str
    category: str
    location: str
    device_type: str
    is_international: str
    previous_transactions: int


# -----------------------------
# ⚙️ Preprocessing Function
# -----------------------------
def preprocess_input(data: Transaction):
    df = pd.DataFrame([data.dict()])

    # Manual encoding (should match training encoding)
    df["is_international"] = df["is_international"].map({"Yes": 1, "No": 0})
    df["device_type"] = df["device_type"].map({"Mobile": 0, "Desktop": 1, "Tablet": 2}).fillna(0)
    df["category"] = df["category"].astype("category").cat.codes
    df["merchant"] = df["merchant"].astype("category").cat.codes
    df["location"] = df["location"].astype("category").cat.codes

    # Scale numeric columns using trained scaler
    df[["amount", "previous_transactions"]] = scaler.transform(
        df[["amount", "previous_transactions"]]
    )

    return df


# -----------------------------
# 🌍 Root Route
# -----------------------------
@app.get("/")
def home():
    return {"message": "💳 Credit Card Fraud Detection API is live 🚀"}


# -----------------------------
# 🔮 Prediction Endpoint
# -----------------------------
@app.post("/predict")
def predict_fraud(transaction: Transaction):
    df = preprocess_input(transaction)
    prediction = model.predict(df)[0]
    result = "🚨 Fraudulent Transaction" if prediction == 1 else "✅ Genuine Transaction"
    return {"prediction": int(prediction), "message": result}
