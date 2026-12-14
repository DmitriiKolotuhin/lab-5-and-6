import math

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, roc_auc_score

from app.trip_data import REFERENCE_SIZE, load_trips
from src.data_validation import PRICE_THRESHOLD
from src.preprocessing import prepare_features


def score_predictions(actual, fares, classes, probabilities):
    actual, fares = pd.Series(actual, dtype=float), pd.Series(fares, dtype=float)
    labels = actual.ge(PRICE_THRESHOLD)
    return {
        "size": len(actual),
        "rmse": math.sqrt(((actual - fares) ** 2).mean()),
        "mae": float(mean_absolute_error(actual, fares)),
        "accuracy": float(accuracy_score(labels, classes)),
        "f1": float(f1_score(labels, classes, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)) if labels.nunique() == 2 else None,
    }


def score_models(models, features, actual):
    return score_predictions(
        actual, models.regressor.predict(features), models.classifier.predict(features),
        models.classifier.predict_proba(features)[:, 1],
    )


def baseline(path, models):
    trips = load_trips(path, limit=REFERENCE_SIZE, labelled=True)
    features = prepare_features(pd.DataFrame([trip for trip, _ in trips]))
    return score_models(models, features, [fare for _, fare in trips])


def quality_status(rows, reference, minimum, rmse_increase=0.5, f1_decrease=0.2):
    if not rows:
        return {"status": "insufficient_data", "size": 0}
    scenario = rows[0]["scenario"]
    rows = [row for row in rows if row["scenario"] == scenario]
    if len(rows) < minimum:
        return {"status": "insufficient_data", "size": len(rows), "scenario": scenario}
    score = score_predictions(
        [row["actual_total_usd"] for row in rows],
        [row["predicted_total_usd"] for row in rows],
        [row["expensive_trip"] for row in rows],
        [row["expensive_trip_probability"] for row in rows],
    )
    rmse_ratio = score["rmse"] / reference["rmse"] if reference["rmse"] > 0 else None
    f1_ratio = score["f1"] / reference["f1"] if reference["f1"] > 0 else None
    return {
        "status": "ready", **score, "scenario": scenario,
        "baseline": reference, "rmse_ratio": rmse_ratio, "f1_ratio": f1_ratio,
        "degraded": (rmse_ratio is not None and rmse_ratio > 1 + rmse_increase)
        or (f1_ratio is not None and f1_ratio < 1 - f1_decrease),
    }
