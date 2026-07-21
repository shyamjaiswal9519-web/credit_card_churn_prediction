# credit_card_churn_prediction
End-to-end churn prediction pipeline — 5 ML models compared, XGBoost selected, SHAP-based interpretability for actionable retention insights
# Credit Card Customer Churn Prediction

End-to-end machine learning project predicting credit card customer churn,
with model interpretability via SHAP. Built to help a retention team
identify at-risk customers *before* they churn — and understand *why*.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Model-green)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)

## Project Summary

Banks lose significant revenue when credit card customers stop using
their cards. This project builds a classification model that predicts
churn risk from customer demographic and account activity data, then
explains which factors drive each prediction using SHAP.

**Result:** XGBoost achieved **89.6% F1-score** and **88.7% recall** on
the churn class — catching ~9 out of 10 at-risk customers — outperforming
Logistic Regression, KNN, Decision Tree, and Random Forest.

## Repository Contents

| File | Description |
|---|---|
| `Credit Card Churn Predction.py` | Full pipeline: EDA → preprocessing → 5-model comparison → SHAP analysis |
| `Credit Card Churn Prediction.ipynb` | Jupyter Notebbok |
| `churn_model_xgb.pkl` | Trained XGBoost model (final selected model) |
| `model_columns.pkl` | Required feature column order for scoring new data |
| `requirements.txt` | Python dependencies |

## Dataset

[Credit Card Customers dataset](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers)
(Kaggle) — 10,127 customers, ~16% churn rate.

## Methodology

1. **Data cleaning** — dropped identifier column and two leakage columns
   present in the raw dataset
2. **Feature engineering** — ordinal encoding for naturally-ordered
   categories, one-hot encoding for nominal categories
3. **Model comparison** — trained and evaluated 5 classifiers:

   | Model | Accuracy | Precision | Recall | F1 |
   |---|---|---|---|---|
   | **XGBoost** | **96.7%** | 90.6% | **88.7%** | **89.6%** |
   | Random Forest | 95.6% | **92.8%** | 78.6% | 85.1% |
   | Decision Tree | 92.7% | 77.0% | 77.7% | 77.3% |
   | Logistic Regression | 90.3% | 77.8% | 55.7% | 64.9% |
   | KNN | 89.5% | 80.0% | 46.5% | 58.8% |

4. **Interpretability** — SHAP (TreeExplainer) for global feature
   importance and individual prediction explanations

## Key Finding

`Total_Trans_Ct` (transaction count) is by far the strongest churn
predictor — customers with declining transaction activity are the
clearest early warning sign for retention teams.

## Usage

```bash
pip install -r requirements.txt
```

```python
import joblib

model = joblib.load('churn_model_xgb.pkl')
columns = joblib.load('model_columns.pkl')

churn_probability = model.predict_proba(new_customer_df[columns])[:, 1]
```

## Tech Stack

Python · pandas · scikit-learn · XGBoost · SHAP · matplotlib · seaborn
