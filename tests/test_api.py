from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.inference import TaxiModels
from app.main import create_app
from app.schemas import TaxiRequest
from src.preprocessing import prepare_features

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


@pytest.fixture
def payload():
    return TaxiRequest.model_json_schema()["example"]


@pytest.fixture
def client():
    with TestClient(create_app(MODEL_DIR)) as test_client:
        yield test_client


@pytest.mark.parametrize("route", ["/", "/docs", "/redoc", "/openapi.json"])
def test_routes(client, route):
    assert client.get(route).status_code == 200


def test_model_ready(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_ready": True}


def test_missing_models_return_unavailable(tmp_path, payload):
    with TestClient(create_app(tmp_path)) as unavailable_client:
        response = unavailable_client.get("/health")
        assert response.status_code == 503
        assert response.json() == {"status": "unavailable", "model_ready": False}
        assert unavailable_client.post("/predict", json=payload).status_code == 503


def test_prediction_matches_direct_inference(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    models = TaxiModels.load(MODEL_DIR)
    features = prepare_features(pd.DataFrame([payload]))
    assert response.json() == {
        "predicted_total_usd": pytest.approx(float(models.regressor.predict(features)[0])),
        "expensive_trip": bool(models.classifier.predict(features)[0]),
        "expensive_trip_probability": pytest.approx(
            float(models.classifier.predict_proba(features)[0, 1])
        ),
        "expensive_trip_threshold_usd": 30.0,
    }


def test_optional_values_can_be_imputed(client, payload):
    required = ("tpep_pickup_datetime", "passenger_count", "trip_distance")
    response = client.post("/predict", json={field: payload[field] for field in required})
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("trip_distance", "1.59"),
        ("trip_distance", 0),
        ("passenger_count", 9),
        ("passenger_count", True),
        ("pickup_longitude", 0),
        ("dropoff_latitude", 50),
        ("tpep_pickup_datetime", "yesterday"),
        ("tpep_pickup_datetime", "2015-01-15T19:05:39Z"),
        ("tpep_pickup_datetime", 1421348739),
        ("total_amount", 30.0),
    ],
)
def test_invalid_values(client, payload, field, value):
    response = client.post("/predict", json={**payload, field: value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


@pytest.mark.parametrize("field", ["tpep_pickup_datetime", "passenger_count", "trip_distance"])
def test_required_fields(client, payload, field):
    del payload[field]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]
