
import joblib
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "tuned_random_forest_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"

# Load trained model and scaler
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


def predict_transaction(transaction):
    """
    Predict whether a credit card transaction is fraudulent.
    transaction must contain all 30 model features.
    """

    features = pd.DataFrame([transaction])

    # Scale Time and Amount
    features[["Time", "Amount"]] = scaler.transform(
        features[["Time", "Amount"]]
    )

    prediction = model.predict(features)[0]
    score = model.predict_proba(features)[0][1]

    result = "Fraudulent" if prediction == 1 else "Legitimate"

    return {
        "prediction": result,
        "fraud_score": round(float(score) * 100, 2)
    }
