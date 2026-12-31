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
Add your test PR-AUC, precision and recall here.

## Limitations
- V1 to V28 are anonymised, so explanations are not business-readable.
- Random split, not a time-based one.
- Test samples in `test_api.py` may come from training data; it only checks the API works.

## Practice data
The included creditcard.csv is SYNTHETIC (random, made up) so the code can run immediately. Its results mean nothing. Replace it with the Kaggle file, then run train.py again.
