"""
ChurnGuard - Predictive Customer Retention Analytics
Training script: loads data, cleans it, builds a preprocessing + model pipeline,
compares algorithms, and saves the best pipeline for deployment.
"""

import pandas as pd
import numpy as np
import joblib
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
os.makedirs(MODEL_DIR, exist_ok=True)


def load_and_clean_data(path):
    df = pd.read_csv(path)

    # Drop customerID - not predictive
    df = df.drop(columns=["customerID"])

    # TotalCharges has blank strings for new customers (tenure=0) -> convert & fill
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"])

    # Target: Yes/No -> 1/0
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    return df


def build_pipeline(numeric_features, categorical_features, model):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])
    return pipeline


def evaluate(name, pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }
    print(f"\n--- {name} ---")
    for k, v in metrics.items():
        if k != "model":
            print(f"{k:>10}: {v}")
    print(confusion_matrix(y_test, y_pred))
    return metrics


def main():
    print("Loading and cleaning data...")
    df = load_and_clean_data(DATA_PATH)
    print(f"Dataset shape after cleaning: {df.shape}")
    print(f"Churn rate: {df['Churn'].mean():.2%}")

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical_features = [c for c in X.columns if c not in numeric_features]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42, class_weight="balanced"
        ),
    }

    results = []
    fitted_pipelines = {}

    for name, model in models.items():
        pipeline = build_pipeline(numeric_features, categorical_features, model)
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
        results.append(evaluate(name, pipeline, X_test, y_test))

    # Pick best model by F1 score (good balance for imbalanced churn data)
    best = max(results, key=lambda r: r["f1_score"])
    best_name = best["model"]
    best_pipeline = fitted_pipelines[best_name]

    print(f"\n>>> Best model selected: {best_name} (F1 = {best['f1_score']})")

    # Save pipeline (includes preprocessing + model, so app.py can use raw inputs)
    joblib.dump(best_pipeline, os.path.join(MODEL_DIR, "churn_pipeline.pkl"))

    # Save metrics + feature schema for the app / README
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=2)

    schema = {
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "categorical_options": {c: sorted(X[c].unique().tolist()) for c in categorical_features},
    }
    with open(os.path.join(MODEL_DIR, "schema.json"), "w") as f:
        json.dump(schema, f, indent=2)

    print("\nSaved: model/churn_pipeline.pkl, model/metrics.json, model/schema.json")

    # Print full classification report for the best model
    y_pred = best_pipeline.predict(X_test)
    print("\nClassification Report (Best Model):")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))


if __name__ == "__main__":
    main()
