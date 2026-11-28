# 📊 ChurnGuard — Predictive Customer Retention Analytics

An end-to-end machine learning project that predicts whether a telecom customer is likely to churn (leave the service), and serves the model through an interactive Streamlit web app for real-time risk scoring.

## Problem Statement

Customer churn directly hits recurring revenue. Retention teams need to know **which customers are at risk before they leave**, not after. ChurnGuard analyzes customer account, service, and billing data to flag high-risk customers so teams can act proactively (offers, outreach, support).

## Dataset

- **Source:** [IBM Telco Customer Churn dataset](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)
- **Size:** 7,043 customers, 21 columns (demographics, subscribed services, contract & billing info, churn label)
- **Target:** `Churn` (Yes/No) — 26.5% churn rate (imbalanced, handled via `class_weight="balanced"`)

## Project Structure

```
churnguard/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── src/
│   └── train.py              # Full training pipeline
├── model/
│   ├── churn_pipeline.pkl    # Saved sklearn Pipeline (preprocessing + model)
│   ├── metrics.json          # Evaluation results for all models tried
│   └── schema.json           # Feature schema used to build the app form
├── app/
│   └── app.py                # Streamlit deployment app
├── requirements.txt
└── README.md
```

## Approach / Workflow

1. **Data Cleaning** — dropped non-predictive `customerID`, converted `TotalCharges` to numeric (11 blank values from new customers with 0 tenure, filled using `MonthlyCharges`), encoded target as binary.
2. **Preprocessing** — `ColumnTransformer` with `StandardScaler` for numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`) and `OneHotEncoder` for 16 categorical features (contract type, internet service, payment method, etc.), wrapped in a single sklearn `Pipeline` so raw inputs can be passed directly at inference time.
3. **Model Comparison** — trained and evaluated three algorithms:

   | Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
   |---|---|---|---|---|---|
   | Logistic Regression | 0.805 | 0.656 | 0.556 | 0.602 | 0.842 |
   | Decision Tree | 0.791 | 0.634 | 0.505 | 0.563 | 0.835 |
   | **Random Forest (selected)** | 0.769 | 0.549 | 0.714 | **0.621** | 0.840 |

   Random Forest was selected as the best model based on **F1 score**, since churn prediction has class imbalance and recall (catching actual churners) matters more than raw accuracy for a retention use case.
4. **Deployment** — the trained pipeline is serialized with `joblib` and served through a Streamlit app where a user fills in a customer's profile and gets an instant churn risk score with a recommended action.

## How to Run Locally

```bash
# 1. Clone the repo and move into the project folder
git clone <your-repo-url>
cd churnguard

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain the model from scratch
python src/train.py

# 4. Launch the app
streamlit run app/app.py
```

The app opens at `http://localhost:8501`.

## Key Talking Points (for interviews)

- **Why F1 over accuracy?** With ~26% churn rate, a model predicting "No Churn" for everyone would score ~74% accuracy while being useless. F1 balances precision and recall for the minority (churn) class.
- **Why a Pipeline object?** Bundling preprocessing + model avoids train/serve skew — the exact same transformations used in training are applied automatically at prediction time, so the Streamlit app can accept raw form inputs.
- **Business impact:** Flagging high-risk customers early lets retention teams target interventions (discounts, contract upgrades, proactive support) instead of blanket campaigns.

## Future Improvements

- Hyperparameter tuning via `GridSearchCV` / `Optuna`
- SHAP values for individual prediction explainability
- Handle class imbalance with SMOTE as an alternative to `class_weight`
- Add model monitoring for data drift once deployed
