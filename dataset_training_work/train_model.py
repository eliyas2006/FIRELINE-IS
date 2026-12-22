import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "core_reference" / "historical_transitions.csv"
OUTPUT = ROOT / "trained_output"
TARGET = "ignited_next_step"
FEATURES = [
    "scenario_id",
    "fuel_density",
    "moisture",
    "slope_deg",
    "wind_toward_target_ms",
    "distance_m",
]


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA)
    if frame[TARGET].isna().any():
        raise ValueError("Target contains missing values")

    X = frame[FEATURES]
    y = frame[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "logistic_regression": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "random_forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
                min_samples_leaf=2,
            )),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingClassifier(
                learning_rate=0.08,
                max_iter=250,
                random_state=42,
            )),
        ]),
    }

    results = {}
    predictions = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        probability = model.predict_proba(X_test)[:, 1]
        predicted = (probability >= 0.5).astype(int)
        results[name] = {
            "roc_auc": float(roc_auc_score(y_test, probability)),
            "accuracy": float(accuracy_score(y_test, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
            "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
            "classification_report": classification_report(
                y_test, predicted, output_dict=True
            ),
        }
        predictions[name] = probability

    best_name = max(results, key=lambda name: results[name]["roc_auc"])
    best_model = models[best_name]
    best_probability = predictions[best_name]
    test_frame = X_test.copy()
    test_frame[TARGET] = y_test
    test_frame["predicted_probability"] = best_probability
    test_frame["predicted_label"] = (best_probability >= 0.5).astype(int)
    test_frame.to_csv(OUTPUT / "test_predictions.csv", index=False)

    joblib.dump(best_model, OUTPUT / "best_model.joblib")
    metadata = {
        "data_file": str(DATA.relative_to(ROOT)),
        "target": TARGET,
        "features": FEATURES,
        "row_count": int(len(frame)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "target_counts": {str(k): int(v) for k, v in y.value_counts().items()},
        "split": "random stratified 80/20, random_state=42",
        "models_tested": results,
        "selected_model": best_name,
    }
    (OUTPUT / "metrics.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
