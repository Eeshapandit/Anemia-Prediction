"""Train and evaluate anemia classifiers.

Usage:
    python src/train.py

Outputs:
    models/anemia_model.joblib   best pipeline (scaler + model)
    models/metrics.json          cross validation and test metrics for every model
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "anemia.csv"
MODELS = ROOT / "models"
FEATURES = ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"]
TARGET = "Result"
SEED = 42


def load_data(path: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.drop_duplicates().reset_index(drop=True)


def clinical_rule(X: pd.DataFrame) -> np.ndarray:
    """Gender specific hemoglobin cutoff that reproduces the dataset labels."""
    cutoff = np.where(X["Gender"] == 1, 13.5, 12.0)
    return (X["Hemoglobin"] < cutoff).astype(int).to_numpy()


def candidate_models() -> dict[str, Pipeline]:
    def pipe(model, interactions: bool = False) -> Pipeline:
        steps = []
        if interactions:
            steps.append(("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)))
        steps += [("scaler", StandardScaler()), ("model", model)]
        return Pipeline(steps)

    return {
        "Logistic Regression": pipe(LogisticRegression(max_iter=1000)),
        "Logistic Regression + interactions": pipe(LogisticRegression(C=10, max_iter=5000), interactions=True),
        "Decision Tree": pipe(DecisionTreeClassifier(max_depth=4, random_state=SEED)),
        "Random Forest": pipe(RandomForestClassifier(n_estimators=300, random_state=SEED)),
        "Gradient Boosting": pipe(GradientBoostingClassifier(random_state=SEED)),
        "KNN (k=15)": pipe(KNeighborsClassifier(n_neighbors=15)),
    }


def main() -> None:
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = ["accuracy", "roc_auc", "f1", "recall"]
    results: dict[str, dict] = {}

    rule_pred = clinical_rule(X_test)
    results["Clinical rule (baseline)"] = {
        "cv_accuracy": None,
        "cv_roc_auc": None,
        "test_accuracy": accuracy_score(y_test, rule_pred),
        "test_recall": recall_score(y_test, rule_pred),
        "test_f1": f1_score(y_test, rule_pred),
        "test_roc_auc": None,
    }

    fitted = {}
    for name, model in candidate_models().items():
        cvr = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results[name] = {
            "cv_accuracy": float(cvr["test_accuracy"].mean()),
            "cv_roc_auc": float(cvr["test_roc_auc"].mean()),
            "test_accuracy": accuracy_score(y_test, pred),
            "test_recall": recall_score(y_test, pred),
            "test_f1": f1_score(y_test, pred),
            "test_roc_auc": roc_auc_score(y_test, proba),
        }
        fitted[name] = model

    # Pick by CV accuracy, tie break on CV AUC. Prefer simpler models on exact ties (dict order).
    best_name = max(fitted, key=lambda n: (round(results[n]["cv_accuracy"], 3), round(results[n]["cv_roc_auc"], 3)))
    best = candidate_models()[best_name].fit(X, y)  # refit on all data for the app

    MODELS.mkdir(exist_ok=True)
    joblib.dump({"pipeline": best, "features": FEATURES, "model_name": best_name}, MODELS / "anemia_model.joblib")
    summary = {
        "rows_raw": int(len(pd.read_csv(DATA))),
        "rows_after_dedup": int(len(df)),
        "class_balance": {str(k): float(v) for k, v in y.value_counts(normalize=True).items()},
        "best_model": best_name,
        "results": results,
    }
    (MODELS / "metrics.json").write_text(json.dumps(summary, indent=2))

    table = pd.DataFrame(results).T.round(3)
    print(table.to_string())
    print(f"\nBest model: {best_name}  ->  saved to models/anemia_model.joblib")


if __name__ == "__main__":
    main()
