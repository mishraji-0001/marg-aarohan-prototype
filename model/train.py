"""
Train the MARG AAROHAN hazard classifier.

Trains a RandomForest on road conditions -> risk band, evaluates it with a
held-out split and 5-fold cross-validation, and saves the model plus metrics.

Run:
    python model/train.py
"""

import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "hazards.csv")
MODEL_OUT = os.path.join(HERE, "marg_classifier.joblib")
METRICS_OUT = os.path.join(HERE, "metrics.json")

FEATURES = [
    "surface_quality",
    "visibility_m",
    "curve_severity",
    "traffic_density",
    "has_warning_sign",
    "speed_limit_kmph",
    "rainfall_mm",
    "is_night",
]
LABEL = "risk_band"
CLASSES = ["LOW", "MODERATE", "HIGH", "CRITICAL"]


def main() -> dict:
    df = pd.read_csv(DATA)
    X = df[FEATURES]
    y = df[LABEL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    cv = cross_val_score(clf, X, y, cv=5, scoring="accuracy", n_jobs=-1)

    labels = [c for c in CLASSES if c in set(y)]
    report = classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    importance = sorted(
        zip(FEATURES, [round(float(v), 4) for v in clf.feature_importances_]),
        key=lambda t: t[1],
        reverse=True,
    )

    metrics = {
        "rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_accuracy": round(float(test_acc), 4),
        "cv_mean": round(float(cv.mean()), 4),
        "cv_std": round(float(cv.std()), 4),
        "cv_folds": [round(float(v), 4) for v in cv],
        "classes": labels,
        "per_class_f1": {k: round(report[k]["f1-score"], 3) for k in labels if k in report},
        "confusion_matrix": cm.tolist(),
        "feature_importance": importance,
    }

    joblib.dump({"model": clf, "features": FEATURES, "classes": labels}, MODEL_OUT)
    with open(METRICS_OUT, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"rows            : {metrics['rows']}")
    print(f"test accuracy   : {metrics['test_accuracy']:.4f}")
    print(f"5-fold CV       : {metrics['cv_mean']:.4f} +/- {metrics['cv_std']:.4f}")
    print(f"per-class F1    : {metrics['per_class_f1']}")
    print("confusion matrix:")
    for row, name in zip(cm, labels):
        print(f"  {name:9s} {row}")
    print("top features:")
    for name, score in importance[:5]:
        print(f"  {name:18s} {score:.3f}")
    print("saved:", MODEL_OUT)
    return metrics


if __name__ == "__main__":
    main()
