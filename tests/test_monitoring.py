from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from app.drift import DriftSettings, compare, current_frame, reference_frame
from app.inference import TaxiModels
from app.main import create_app
from app.schemas import TaxiRequest
from app.trip_data import REFERENCE_FILE, REFERENCE_SIZE, load_trips
from src.data_validation import FEATURES

MODELS = Path(__file__).resolve().parents[1] / "models"
PAYLOAD = TaxiRequest.model_json_schema()["example"]


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(MODELS, tmp_path / "inference.sqlite3")) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def reference():
    return reference_frame(REFERENCE_FILE, TaxiModels.load(MODELS))


def test_prediction_log_and_reopening_database(tmp_path):
    database = tmp_path / "inference.sqlite3"
    with TestClient(create_app(MODELS, database)) as api:
        response = api.post("/predict", json=PAYLOAD)
        assert response.status_code == 200
    with TestClient(create_app(MODELS, database)) as restarted:
        row, = restarted.get("/inference-logs").json()["records"]
    assert row["request_id"] == response.headers["X-Request-ID"]
    assert row["http_status"] == 200
    assert row["inputs"] == PAYLOAD
    assert row["model_version"]
    assert row["received_at"].endswith("+00:00")
    assert row["request_seconds"] >= row["inference_seconds"] > 0
    assert row["predicted_total_usd"] == response.json()["predicted_total_usd"]
    assert row["expensive_trip"] == response.json()["expensive_trip"]
    assert row["expensive_trip_probability"] == response.json()["expensive_trip_probability"]


def test_rejected_input_is_logged_without_secrets_or_predictions(client):
    response = client.post("/predict", json={
        **PAYLOAD, "trip_distance": "secret", "token": "private"
    })
    row, = client.get("/inference-logs").json()["records"]
    assert response.status_code == row["http_status"] == 422
    assert row["request_id"] == response.headers["X-Request-ID"]
    assert row["error"] and row["predicted_total_usd"] is None
    assert "secret" not in str(row) and "private" not in str(row) and "token" not in str(row)
    assert client.app.state.journal.read(100, model_version=row["model_version"]) == []


def test_malformed_json_is_logged(client):
    response = client.post("/predict", content="{", headers={"Content-Type": "application/json"})
    row, = client.get("/inference-logs").json()["records"]
    assert response.status_code == row["http_status"] == 422
    assert row["inputs"] == {}
    assert row["error"][0]["code"] == "json_invalid"


def test_model_unavailable_is_logged(tmp_path):
    with TestClient(create_app(tmp_path, tmp_path / "inference.sqlite3")) as api:
        assert api.post("/predict", json=PAYLOAD).status_code == 503
        row, = api.get("/inference-logs").json()["records"]
    assert row["error"] == [{"code": "model_unavailable"}]
    assert row["inputs"] == PAYLOAD and row["model_version"] is None


def test_log_pagination(client):
    for _ in range(2):
        client.post("/predict", json=PAYLOAD)
    newest, = client.get("/inference-logs?limit=1").json()["records"]
    older, = client.get(
        "/inference-logs", params={"limit": 1, "before": newest["sequence"]}
    ).json()["records"]
    assert older["sequence"] < newest["sequence"]


def test_metrics_use_actual_requests_and_predictions(client):
    result = client.post("/predict", json=PAYLOAD).json()
    client.post("/predict", json={})
    metrics = {
        (sample.name, tuple(sample.labels.items())): sample.value
        for family in text_string_to_metric_families(client.get("/metrics").text)
        for sample in family.samples
    }
    assert metrics["taxi_requests_total", (("outcome", "success"),)] == 1
    assert metrics["taxi_requests_total", (("outcome", "error"),)] == 1
    assert metrics["taxi_passenger_trips_total", (("passengers", "1"),)] == 1
    assert metrics["taxi_request_seconds_count", ()] == 2
    assert metrics["taxi_inference_seconds_count", ()] == 1
    assert metrics["taxi_mean_fare_usd", ()] == result["predicted_total_usd"]
    assert metrics["taxi_mean_distance_miles", ()] == PAYLOAD["trip_distance"]
    assert metrics["taxi_expensive_share", ()] == result["expensive_trip"]
    assert metrics["taxi_model_ready", ()] == 1
    assert metrics["taxi_window_size", ()] == 1


def test_reference_and_current_use_serving_features(client, reference):
    assert len(reference) > 700
    assert load_trips(REFERENCE_FILE, skip=REFERENCE_SIZE)
    answer = client.post("/predict", json=PAYLOAD).json()
    client.post("/predict", json={})
    state = client.app.state
    current = current_frame(state.journal.read(100, model_version=state.model_version))
    assert tuple(current.columns) == tuple(reference.columns) == (
        *FEATURES, "predicted_total_usd", "expensive_trip"
    )
    assert len(current) == 1
    assert current.loc[0, "pickup_hour"] == 19
    assert current.loc[0, "predicted_total_usd"] == answer["predicted_total_usd"]


def test_insufficient_data_is_not_a_negative_decision(reference):
    result, report = compare(reference, reference.head(5), DriftSettings())
    assert result["status"] == "insufficient_data"
    assert result["window_size"] == 5
    assert result["drift_detected"] is None
    assert report is None


def test_no_drift_for_identical_data(reference):
    result, report = compare(reference, reference, DriftSettings())
    assert report is not None
    assert result["status"] == "ready"
    assert result["drift_detected"] is False
    assert result["drift_share"] == 0


def test_evidently_detects_strong_drift_and_writes_report(reference, tmp_path):
    current = reference.assign(
        trip_distance=50.0, passenger_count=8, VendorID=99, predicted_total_usd=500.0
    )
    result, report = compare(reference, current, DriftSettings())
    assert result["drift_detected"] is True
    assert set(result["drifted_features"]) == {"trip_distance", "passenger_count", "VendorID"}
    assert result["drift_share"] == pytest.approx(0.3)
    assert result["columns"]["predicted_total_usd"]["drift"] is True
    file = tmp_path / "drift.html"
    report.save_html(str(file))
    assert "html" in file.read_text(encoding="utf-8").lower()[:300]


def test_missing_numerical_values_are_reported(reference):
    current = reference.assign(pickup_latitude=pd.NA)
    result, _ = compare(reference, current, DriftSettings())
    assert result["status"] == "partial"
    assert result["columns"]["pickup_latitude"] == {"status": "insufficient_data"}
