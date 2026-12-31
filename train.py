import glob
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Assumed business costs: change these to suit your case
COST_MISSED_FRAUD = 100
COST_FALSE_ALARM = 5

found = glob.glob("/kaggle/input/**/creditcard.csv", recursive=True) or ["creditcard.csv"]
df = pd.read_csv(found[0]).drop_duplicates()
X, y = df.drop(columns="Class"), df["Class"]

# 70% train, 15% validation, 15% test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

baseline = make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))
baseline.fit(X_train, y_train)
print("Baseline PR-AUC:",
      round(average_precision_score(y_val, baseline.predict_proba(X_val)[:, 1]), 3))

model = XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, eval_metric="aucpr",
    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
    random_state=42)
model.fit(X_train, y_train)
val_prob = model.predict_proba(X_val)[:, 1]
print("XGBoost PR-AUC:", round(average_precision_score(y_val, val_prob), 3))

# Pick the threshold with the lowest cost on validation data
def cost(t):
    pred = val_prob >= t
    return (COST_MISSED_FRAUD * ((y_val == 1) & ~pred).sum()
            + COST_FALSE_ALARM * ((y_val == 0) & pred).sum())

threshold = float(min(np.linspace(0.01, 0.99, 99), key=cost))

test_prob = model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= threshold).astype(int)
print("\nThreshold:", round(threshold, 2))
print("Test PR-AUC:", round(average_precision_score(y_test, test_prob), 3))
print(confusion_matrix(y_test, test_pred))
print(classification_report(y_test, test_pred, digits=3))

joblib.dump({"model": model, "threshold": threshold,
             "features": list(X.columns)}, "model.joblib")
print("Saved model.joblib")
