import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_validation import (
    CLASS_TARGET,
    FEATURES,
    PRICE_THRESHOLD,
    RAW_COLUMNS,
    TARGET,
    validate_prepared_data,
)
from src.preprocessing import prepare_taxi_data

MAX_ROWS = 200_000
SEED = 42


def fit_pipeline(estimator, features, target):
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("estimator", estimator),
        ]
    )
    return pipeline.fit(features, target)


def fit_taxi_models(features, fares):
    classifier = fit_pipeline(
        LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=SEED),
        features,
        fares.ge(PRICE_THRESHOLD),
    )
    return classifier, fit_pipeline(Ridge(alpha=1.0), features, fares)


def train(source: Path, destination: Path) -> dict:
    raw = pd.read_csv(source, usecols=RAW_COLUMNS, nrows=MAX_ROWS, low_memory=False)
    prepared = prepare_taxi_data(raw)
    validate_prepared_data(prepared)
    features = prepared.loc[:, list(FEATURES)]
    labels = prepared[CLASS_TARGET]
    fares = prepared[TARGET].astype(float)
    if len(prepared) < 100 or labels.value_counts().reindex([0, 1], fill_value=0).min() < 2:
        raise ValueError("Insufficient valid rows or classes for training")

    train_idx, test_idx = train_test_split(
        np.arange(len(prepared)), test_size=0.2, random_state=SEED, stratify=labels
    )
    train_features, test_features = features.iloc[train_idx], features.iloc[test_idx]
    classifier, regressor = fit_taxi_models(train_features, fares.iloc[train_idx])

    test_labels = labels.iloc[test_idx]
    probabilities = classifier.predict_proba(test_features)[:, 1]
    classes = classifier.predict(test_features)
    predicted_fares = regressor.predict(test_features)
    metrics = {
        "source_rows": len(raw),
        "clean_rows": len(prepared),
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "roc_auc": roc_auc_score(test_labels, probabilities),
        "f1": f1_score(test_labels, classes),
        "accuracy": accuracy_score(test_labels, classes),
        "rmse": float(np.sqrt(mean_squared_error(fares.iloc[test_idx], predicted_fares))),
    }
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, destination / "model_classification.joblib", compress=3)
    joblib.dump(regressor, destination / "model_regression.joblib", compress=3)
    metrics_file = destination / "metrics.json"
    metrics_file.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("models"))
    args = parser.parse_args()
    print(f"Classification threshold: {PRICE_THRESHOLD:g} USD")
    print(json.dumps(train(args.data, args.output), indent=2))


if __name__ == "__main__":
    main()
