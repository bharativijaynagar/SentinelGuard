import joblib
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException

bundle = joblib.load("model.joblib")
model, threshold, features = bundle["model"], bundle["threshold"], bundle["features"]
app = FastAPI(title="SentinelGuard")

@app.get("/")
def home():
    return {"status": "running", "docs": "/docs"}

@app.post("/score")
def score(transaction: dict[str, float]):
    missing = [f for f in features if f not in transaction]
    if missing:
        raise HTTPException(422, f"Missing fields: {missing}")
    row = pd.DataFrame([transaction])[features]
    prob = float(model.predict_proba(row)[0, 1])
    # SHAP values from XGBoost (last value is the bias term)
    shap_values = model.get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0][:-1]
    top = sorted(zip(features, shap_values), key=lambda p: abs(p[1]), reverse=True)[:5]
    return {"fraud_score": round(prob, 4),
            "flagged": prob >= threshold,
            "top_reasons": {name: round(float(v), 3) for name, v in top}}
