"""Repeat-purchase classification: logistic regression vs tree models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUMERIC = ["age", "tenure_days", "n_orders", "total_spend", "avg_order_value",
           "recency_days", "customer_lifetime_days", "avg_discount_pct",
           "coupon_share", "n_channels", "return_rate", "cancel_rate",
           "n_categories", "n_brands", "avg_basket_units", "n_reviews",
           "avg_rating_given", "has_purchased", "is_repeat_buyer", "spend_per_month"]
CATEGORICAL = ["gender", "city", "skin_type", "acquisition_channel"]
BOOLEAN = ["email_opt_in", "is_loyalty_member"]
TARGET = "target_purchase_next_6m"


def _preprocessor(scale: bool) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), NUMERIC + BOOLEAN),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])


def train_models(features: pd.DataFrame, random_state: int = 42):
    """Train three classifiers; return (comparison, importances, roc data, split info)."""
    data = features.copy()
    for col in NUMERIC + BOOLEAN:
        data[col] = pd.to_numeric(data[col], errors="coerce").astype("float")
    for col in CATEGORICAL:
        data[col] = data[col].astype(object).where(data[col].notna(), np.nan)
    X, y = data[NUMERIC + BOOLEAN + CATEGORICAL], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y)

    models = {
        "Logistic Regression": Pipeline([
            ("prep", _preprocessor(scale=True)),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "Decision Tree": Pipeline([
            ("prep", _preprocessor(scale=False)),
            ("model", DecisionTreeClassifier(max_depth=6, min_samples_leaf=40,
                                             class_weight="balanced",
                                             random_state=random_state)),
        ]),
        "Random Forest": Pipeline([
            ("prep", _preprocessor(scale=False)),
            ("model", RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                             class_weight="balanced_subsample",
                                             random_state=random_state, n_jobs=-1)),
        ]),
    }

    rows, roc = [], {}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        rows.append({
            "model": name,
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(tp / (tp + fp), 4) if tp + fp else 0,
            "recall": round(tp / (tp + fn), 4) if tp + fn else 0,
            "true_positives": int(tp), "false_positives": int(fp),
            "false_negatives": int(fn), "true_negatives": int(tn),
        })
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc[name] = (fpr, tpr)
        fitted[name] = model

    # Feature importance from the random forest, mapped back to source columns.
    forest = fitted["Random Forest"]
    names = forest.named_steps["prep"].get_feature_names_out()
    importances = pd.DataFrame({
        "feature": [n.split("__", 1)[-1] for n in names],
        "importance": forest.named_steps["model"].feature_importances_,
    })
    importances["source_feature"] = importances["feature"].str.replace(
        r"^(gender|city|skin_type|acquisition_channel)_.*", r"\1", regex=True)
    importances = (importances.groupby("source_feature", as_index=False)["importance"]
                   .sum().sort_values("importance", ascending=False))
    importances["importance"] = importances["importance"].round(4)

    info = {"n_customers": len(data), "n_train": len(X_train), "n_test": len(X_test),
            "target_rate": float(y.mean()), "test_target_rate": float(y_test.mean())}
    return pd.DataFrame(rows), importances, roc, info
