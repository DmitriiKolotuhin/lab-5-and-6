import asyncio
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift

from app.quality import baseline, quality_status
from app.trip_data import LABELLED_FILE, REFERENCE_SIZE, load_trips
from src.data_validation import FEATURES
from src.preprocessing import prepare_features

logger = logging.getLogger(__name__)
OUTPUTS = ("predicted_total_usd", "expensive_trip")
CATEGORICAL = {"VendorID", "RateCodeID", "passenger_count", "pickup_hour", "pickup_weekday",
               "expensive_trip"}


@dataclass(frozen=True)
class DriftSettings:
    window: int = 300
    minimum: int = 100
    interval: float = 30
    share: float = 0.3
    numeric: float = 0.2
    categorical: float = 0.12

    @classmethod
    def from_env(cls):
        config = cls(
            window=int(os.getenv("TAXI_DRIFT_WINDOW", "300")),
            minimum=int(os.getenv("TAXI_DRIFT_MIN", "100")),
            interval=float(os.getenv("TAXI_DRIFT_INTERVAL", "30")),
            share=float(os.getenv("TAXI_DRIFT_SHARE", "0.3")),
            numeric=float(os.getenv("TAXI_DRIFT_NUMERIC", "0.2")),
            categorical=float(os.getenv("TAXI_DRIFT_CATEGORICAL", "0.12")),
        )
        if not (
            2 <= config.minimum <= config.window <= 10000 and 0 < config.interval
            and math.isfinite(config.interval) and 0 < config.share <= 1
            and 0 < config.numeric < math.inf and 0 < config.categorical <= 1
        ):
            raise ValueError("Invalid drift settings")
        return config


def reference_frame(path, models):
    trips = load_trips(path, limit=REFERENCE_SIZE)
    features = prepare_features(pd.DataFrame(trips))
    return features.assign(
        predicted_total_usd=models.regressor.predict(features),
        expensive_trip=models.classifier.predict(features),
    )


def current_frame(rows):
    if not rows:
        return pd.DataFrame(columns=[*FEATURES, *OUTPUTS])
    features = prepare_features(pd.DataFrame([row["inputs"] for row in rows]))
    return features.assign(**{column: [row[column] for row in rows] for column in OUTPUTS})


def compare(reference, current, config):
    result = {
        "status": "insufficient_data",
        "reference_size": len(reference),
        "window_size": len(current),
        "checked_at": time.time(),
        "drift_detected": None,
        "drift_share": None,
        "drifted_features": [],
        "columns": {},
    }
    if min(len(reference), len(current)) < config.minimum:
        return result, None

    reference, current = reference.copy(), current.copy()
    metrics = {}
    numeric = []
    categorical = []
    for column in (*FEATURES, *OUTPUTS):
        if column in CATEGORICAL:
            categorical.append(column)
            for frame in (reference, current):
                frame[column] = frame[column].astype("Int64").astype("string").fillna("missing")
            method, threshold = "jensenshannon", config.categorical
        elif min(reference[column].count(), current[column].count()) >= config.minimum:
            numeric.append(column)
            method, threshold = "wasserstein", config.numeric
        else:
            result["columns"][column] = {"status": "insufficient_data"}
            continue
        metrics[column] = ValueDrift(column=column, method=method, threshold=threshold)

    definition = DataDefinition(numerical_columns=numeric, categorical_columns=categorical)
    snapshot = Report(list(metrics.values())).run(
        Dataset.from_pandas(current, data_definition=definition),
        Dataset.from_pandas(reference, data_definition=definition),
    )
    for column, metric in metrics.items():
        score = float(snapshot.context.get_metric_result(metric).value)
        result["columns"][column] = {
            "method": metric.method, "threshold": metric.threshold,
            "score": score if math.isfinite(score) else None,
            "drift": score >= metric.threshold if math.isfinite(score) else None,
        }

    evaluated = [name for name in FEATURES if result["columns"][name].get("drift") is not None]
    changed = [name for name in evaluated if result["columns"][name]["drift"]]
    result["status"] = "ready" if len(evaluated) == len(FEATURES) else "partial"
    if evaluated:
        result["drift_share"] = len(changed) / len(evaluated)
        confirmed = len(changed) / len(FEATURES) >= config.share
        if confirmed or result["status"] == "ready":
            result["drift_detected"] = confirmed
    result["drifted_features"] = changed
    return result, snapshot


def analyze_window(state, reference, config, report_path):
    rows = state.journal.read(config.window, model_version=state.model_version)
    result, snapshot = compare(reference, current_frame(rows), config)
    if snapshot is not None:
        temporary = report_path.with_suffix(".tmp")
        snapshot.save_html(str(temporary))
        temporary.replace(report_path)
    return result


async def run_monitor(state, reference_path: Path, config, report_path: Path, stop):
    previous = None
    while not stop.is_set():
        try:
            active = await asyncio.to_thread(state.registry.get)
            if active is not None:
                if active.version != previous:
                    reference = await asyncio.to_thread(
                        reference_frame, reference_path, active.models
                    )
                    quality_reference = active.quality or await asyncio.to_thread(
                        baseline, LABELLED_FILE, active.models
                    )
                    previous = active.version
                view = SimpleNamespace(journal=state.journal, model_version=active.version)
                state.drift_status = await asyncio.to_thread(
                    analyze_window, view, reference, config, report_path
                )
                rows = await asyncio.to_thread(
                    state.learning.labelled, active.version, config.window
                )
                state.quality = await asyncio.to_thread(
                    monitor_quality, state.learning, rows, active, quality_reference, config
                )
        except Exception:
            logger.exception("Could not run drift check")
            state.drift_status = {"status": "error", "checked_at": time.time()}
            state.quality = {"status": "error", "size": 0}
        try:
            await asyncio.wait_for(stop.wait(), timeout=config.interval)
        except TimeoutError:
            pass


def monitor_quality(learning, rows, active, reference, config):
    scenario = rows[0]["scenario"] if rows else None
    if active.quality is None and scenario in {"normal", "concept-drift"}:
        normal = learning.labelled(active.version, config.window, "normal")
        if scenario == "normal" and len(normal) < config.window:
            return {"status": "insufficient_data", "size": len(normal), "scenario": "normal"}
        if len(normal) >= config.window:
            control = quality_status(normal, reference, config.minimum)
            reference = {
                name: control[name] for name in ("size", "rmse", "mae", "accuracy", "f1", "roc_auc")
            }
    return quality_status(
        rows, reference, config.minimum,
        float(os.getenv("TAXI_RMSE_INCREASE", "0.5")),
        float(os.getenv("TAXI_F1_DECREASE", "0.2")),
    )
