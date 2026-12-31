# SentinelGuard: Credit Card Fraud Detection

XGBoost fraud model with a cost-based threshold, SHAP explanations and a FastAPI service.

## Run (VS Code terminal)
1. Put `creditcard.csv` (Kaggle: Credit Card Fraud Detection) in this folder.
2. `python -m venv .venv`
3. `.venv\Scripts\activate` (Mac/Linux: `source .venv/bin/activate`)
4. `pip install -r requirements.txt`
5. `python train.py`
6. `uvicorn app:app --reload`
7. In a second terminal (activate again): `python test_api.py`

Open http://127.0.0.1:8000/docs to try the API.

## Results
Test set: 42,559 transactions, 71 frauds.
- PR-AUC: 0.786
- Precision: 0.671, Recall: 0.803, F1: 0.731
- Threshold: 0.49
- Frauds caught: 57, missed: 14, false alarms: 28
- Logistic Regression baseline PR-AUC (validation): 0.697

Results come from training on Kaggle. The API (app.py) has not been tested.

## Limitations
- V1 to V28 are anonymised, so explanations are not business-readable.
- Random split, not a time-based one.
- Test samples in `test_api.py` may come from training data; it only checks the API works.

## Run on Kaggle
Import SentinelGuard.ipynb (File > Import Notebook), add the Credit Card Fraud Detection dataset as input, then click Run All.

## Dashboard
Open dashboard.html in a browser. It shows the saved test results (it is not live).
https://bharativijaynagar.github.io/SentinelGuard/dashboard.html
