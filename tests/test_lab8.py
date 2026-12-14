import random
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.feedback import LearningStore
from app.journal import Journal
from app.main import create_app
from app.model_registry import ModelRegistry
from app.quality import quality_status, score_predictions
from app.schemas import TaxiRequest
from app.trainer import choose_candidate, events, receive, tick, training_rows
from app.trip_data import LABELLED_FILE, REFERENCE_SIZE, load_trips
from scripts.send_taxi import select_trips

MODELS = Path(__file__).resolve().parents[1] / "models"


def alert(name="TaxiQualityDegraded"):
    return {"fingerprint": name, "startsAt": "2026-01-01T00:00:00Z",
            "status": "firing", "labels": {"alertname": name}}


def test_feedback_only_accepts_valid_first_label(tmp_path):
    with TestClient(create_app(MODELS, tmp_path / "inference.sqlite3")) as client:
        for inputs, expected in (({}, 422), (TaxiRequest.model_json_schema()["example"], 200)):
            response = client.post("/predict", json=inputs)
            body = {"request_id": response.headers["X-Request-ID"], "actual_total_usd": 25}
            feedback_status = client.post("/feedback", json=body).status_code
            assert feedback_status == (201 if expected == 200 else 404)
        assert client.post("/feedback", json=body).status_code == 409
        assert client.post("/feedback", json={**body, "actual_total_usd": -5}).status_code == 422
        state = client.app.state
        row, = state.learning.labelled(state.model_version, 10)
        assert row["actual_total_usd"] == 25
        assert row["actual_total_usd"] != row["predicted_total_usd"]


def test_metrics_compare_actual_fares():
    value = score_predictions([10, 40], [12, 38], [False, True], [0.1, 0.9])
    assert value == {"size": 2, "rmse": 2, "mae": 2, "accuracy": 1, "f1": 1, "roc_auc": 1}
    assert score_predictions([10, 15], [12, 15], [False, False], [0.1, 0.2])["roc_auc"] is None
    assert quality_status([], value, 2)["status"] == "insufficient_data"


def test_invalid_or_duplicate_alerts_do_not_schedule_training(tmp_path):
    store = LearningStore(Journal(tmp_path / "inference.sqlite3"))
    assert receive(store, [alert("TaxiInvalidRequests"), alert(), alert()]) == 1
    assert len(events(store)) == 1
    assert tick(store, ModelRegistry(MODELS, tmp_path / "trained"), 24, 1) is None
    assert events(store)[0]["status"] == "waiting"
    receive(store, [{**alert(), "status": "resolved"}])
    assert events(store)[0]["status"] == "resolved"


def test_good_and_bad_models_have_different_decisions():
    baseline = {"rmse": 10, "f1": 0.8}
    assert choose_candidate(baseline, {"rmse": 5, "f1": 0.9})
    assert not choose_candidate(baseline, {"rmse": 5, "f1": 0.65})
    assert not choose_candidate(baseline, {"rmse": 11, "f1": 0.9})


def test_training_reuses_no_identical_inputs_or_other_scenarios():
    row = {"inputs": {"passenger_count": 1}, "scenario": "concept-drift"}
    rows, scenario = training_rows([row, row, {**row, "scenario": "observed"}])
    assert rows == [row] and scenario == "concept-drift"


def test_training_activates_both_models_and_recovers_previous(tmp_path):
    registry = ModelRegistry(MODELS, tmp_path / "trained")
    active = registry.get()
    candidate = registry.publish(active.models, {"candidate": {"rmse": 3}}, active.version)
    next_version = registry.publish(active.models, {"candidate": {"rmse": 2}}, candidate)
    assert registry.get().version == next_version
    (registry.storage / next_version / "model_classification.joblib").unlink()
    assert ModelRegistry(MODELS, registry.storage).get().version == candidate


@pytest.fixture
def labelled_reference(tmp_path):
    registry = ModelRegistry(MODELS, tmp_path / "trained")
    active = registry.get()
    trips = load_trips(LABELLED_FILE, skip=REFERENCE_SIZE, limit=180, labelled=True)
    file = tmp_path / "inference.sqlite3"
    with TestClient(create_app(MODELS, file)) as client:
        for trip, fare in trips:
            response = client.post("/predict", json=trip)
            answer = client.post("/feedback", json={
                "request_id": response.headers["X-Request-ID"],
                "actual_total_usd": min(300, round(fare * 2, 2)),
                "scenario": "concept-drift",
            })
            assert answer.status_code == 201
    return registry, LearningStore(Journal(file)), active


def test_worker_trains_and_uses_actual_labels(labelled_reference):
    registry, store, before = labelled_reference
    receive(store, [alert()])
    assert tick(store, registry, 90, 1) == "accepted"
    row = events(store)[0]
    assert row["detail"]["active"]["rmse"] > row["detail"]["candidate"]["rmse"]
    assert row["detail"]["new_version"] == registry.get().version != before.version
    assert receive(store, [alert()]) == 0
    assert tick(store, registry, 90, 1) is None


def test_failed_training_keeps_serving_old_models(labelled_reference, monkeypatch):
    registry, store, before = labelled_reference

    def fail(*args):
        raise ValueError("training failed")

    monkeypatch.setattr("app.trainer.fit_and_compare", fail)
    receive(store, [alert()])
    assert tick(store, registry, 90, 1) == "failed"
    assert registry.get().version == before.version
    assert events(store)[0]["detail"]["error"] == "training_failed"


def test_data_shift_draws_unchanged_real_trips():
    trips = load_trips(LABELLED_FILE, skip=REFERENCE_SIZE, labelled=True)
    selected = select_trips(trips, 30, "data-drift", 1, random.Random(42))
    assert all(row in trips and row[0]["passenger_count"] >= 2 for row in selected)


def test_worker_rejects_candidate_with_worse_quality(labelled_reference, monkeypatch):
    registry, store, before = labelled_reference

    def poor_candidate(*args):
        return before.models, {
            "active": {"rmse": 5, "f1": 0.8},
            "candidate": {"rmse": 10, "f1": 0.1},
        }

    monkeypatch.setattr("app.trainer.fit_and_compare", poor_candidate)
    receive(store, [alert()])
    assert tick(store, registry, 90, 1) == "rejected"
    assert registry.get().version == before.version
    assert events(store)[0]["detail"]["candidate"]["rmse"] == 10
