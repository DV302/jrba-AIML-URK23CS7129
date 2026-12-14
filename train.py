"""Task 2: Train, evaluate, and audit churn models for Malligai Fibernet."""

import json
from pathlib import Path
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from prep import clean_customers, load_raw

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    """Perform a stratified 75/25 train/test split with random_state=42."""
    return train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42,
    )


# AI-assisted (Gemini), checked by me
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Build a leak-free preprocessing + estimator pipeline."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, list(numeric)),
        ("cat", OneHotEncoder(handle_unknown="ignore"), list(categorical)),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("model", model),
    ])


def evaluate(pipe, X_test, y_test):
    """Evaluate a fitted pipeline and return rounded metrics plus confusion matrix."""
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "precision": round(float(precision_score(y_test, pred, pos_label=1, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, pred, pos_label=1, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, pred, pos_label=1, zero_division=0)), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


def group_report(y_true, y_pred, groups):
    """Compute per-group churn counts, actual/predicted churn %, and recall."""
    frame = pd.DataFrame({
        "y_true": list(y_true),
        "y_pred": list(y_pred),
        "group": list(groups),
    })
    rows = []
    group_names = sorted(frame["group"].unique())
    for name in group_names:
        sub = frame[frame["group"] == name]
        actual_pos = int((sub["y_true"] == 1).sum())
        tp = int(((sub["y_true"] == 1) & (sub["y_pred"] == 1)).sum())
        rec = round(tp / actual_pos, 3) if actual_pos > 0 else 0.0
        rows.append({
            "customers": int(len(sub)),
            "actual_churn_pct": round(float(sub["y_true"].mean() * 100), 1),
            "predicted_churn_pct": round(float(sub["y_pred"].mean() * 100), 1),
            "recall": rec,
        })
    return pd.DataFrame(rows, index=group_names)


def _format_metric_line(name, res):
    return (
        f"{name:18s} acc={res['accuracy']:.3f} "
        f"prec={res['precision']:.3f} rec={res['recall']:.3f} "
        f"f1={res['f1']:.3f} conf={res['confusion']}"
    )


def main():
    """Train churn models, run CV, fairness check, and leakage experiment."""
    df = clean_customers(load_raw("data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(df)

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }

    metrics = {}
    fitted_pipes = {}
    for name, estimator in models.items():
        pipe = build_pipeline(estimator).fit(X_train, y_train)
        fitted_pipes[name] = pipe
        res = evaluate(pipe, X_test, y_test)
        metrics[name] = res
        print(_format_metric_line(name, res))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_pipe = build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"))
    cv_scores = cross_val_score(cv_pipe, X_train, y_train, cv=cv, scoring="f1")
    print(f"5-fold CV F1 (logistic_balanced): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # Leakage experiment: add final_bill_raised as a categorical feature.
    leak_features = FEATURES + ["final_bill_raised"]
    X_tr_leak, X_te_leak, y_tr_leak, y_te_leak = split_data(df, features=leak_features)
    leak_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=CATEGORICAL + ["final_bill_raised"],
    ).fit(X_tr_leak, y_tr_leak)
    leak_res = evaluate(leak_pipe, X_te_leak, y_te_leak)
    metrics["leakage"] = leak_res
    print(_format_metric_line("leakage", leak_res))

    # Fairness check by area_type on the test set for logistic_balanced.
    bal_pred = fitted_pipes["logistic_balanced"].predict(X_test)
    fairness = group_report(y_test, bal_pred, df.loc[X_test.index, "area_type"])
    print("\nFairness check (logistic_balanced by area_type):")
    print(fairness.to_string())

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
