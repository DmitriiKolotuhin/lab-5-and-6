import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager, closing
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request, Response
from filelock import FileLock, Timeout
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Gauge, generate_latest
from sklearn.model_selection import train_test_split

from app.feedback import LearningStore
from app.inference import TaxiModels
from app.journal import Journal
from app.model_registry import ModelRegistry
from app.quality import score_models
from src.data_validation import PRICE_THRESHOLD
from src.preprocessing import prepare_features
from src.train import fit_taxi_models

logger = logging.getLogger(__name__)
TRAINING_ALERTS = {"TaxiDataDrift", "TaxiQualityDegraded", "TaxiRegressionError",
                   "TaxiClassificationError"}


def receive(store, alerts):
    inserted = 0
    with closing(store.journal.connect()) as db, db:
        for alert in alerts:
            if not isinstance(alert, dict):
                continue
            name = alert.get("labels", {}).get("alertname")
            fingerprint, started = alert.get("fingerprint"), alert.get("startsAt")
            if name not in TRAINING_ALERTS or not fingerprint or not started:
                continue
            key = f"{fingerprint}:{started}"
            if alert.get("status") == "firing":
                inserted += db.execute(
                    "INSERT OR IGNORE INTO training_event VALUES (?, ?, 'waiting', ?, NULL, NULL)",
                    (key, name, time.time()),
                ).rowcount
            elif alert.get("status") == "resolved":
                db.execute(
                    "UPDATE training_event SET status='resolved', finished_at=? "
                    "WHERE event_id=? AND status='waiting'", (time.time(), key),
                )
    return inserted


def events(store):
    with closing(store.journal.connect()) as db:
        rows = db.execute(
            "SELECT * FROM training_event ORDER BY notified_at DESC LIMIT 100"
        ).fetchall()
    return [dict(row) | {"detail": json.loads(row["detail"] or "null")} for row in rows]


def training_rows(rows):
    if not rows:
        return [], None
    scenario = rows[0]["scenario"]
    unique = {}
    for row in rows:
        if row["scenario"] == scenario:
            key = json.dumps(row["inputs"], sort_keys=True)
            unique.setdefault(key, row)
    return list(unique.values()), scenario


def choose_candidate(old, new):
    return new["rmse"] < old["rmse"] * 0.95 and new["f1"] >= old["f1"] - 0.07


def fit_and_compare(old, rows):
    features = prepare_features(pd.DataFrame([row["inputs"] for row in rows]))
    fares = pd.Series([row["actual_total_usd"] for row in rows])
    classes = fares.ge(PRICE_THRESHOLD)
    if classes.value_counts().reindex([False, True], fill_value=0).min() < 5:
        return None
    train, holdout = train_test_split(
        list(range(len(rows))), test_size=0.25, stratify=classes, random_state=42
    )
    classifier, regressor = fit_taxi_models(features.iloc[train], fares.iloc[train])
    candidate = TaxiModels(classifier, regressor)
    return candidate, {
        "train_size": len(train),
        "holdout_size": len(holdout),
        "active": score_models(old, features.iloc[holdout], fares.iloc[holdout].tolist()),
        "candidate": score_models(
            candidate, features.iloc[holdout], fares.iloc[holdout].tolist()
        ),
    }


def finish(db, event_id, status, detail):
    db.execute(
        "UPDATE training_event SET status=?, finished_at=?, detail=? WHERE event_id=?",
        (status, time.time(), json.dumps(detail, allow_nan=False), event_id),
    )


def tick(store, registry, minimum, cooldown):
    registry.storage.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(registry.storage / "training.lock", timeout=0):
            return train_pending(store, registry, minimum, cooldown)
    except Timeout:
        return None


def train_pending(store, registry, minimum, cooldown):
    active = registry.get()
    if active is None:
        return None
    with closing(store.journal.connect()) as db, db:
        interrupted = db.execute(
            "SELECT event_id, detail FROM training_event WHERE status='running'"
        ).fetchall()
        pointer = registry.pointer
        for item in interrupted:
            detail = json.loads(item["detail"])
            metadata = registry.storage / active.version / "training.json"
            if pointer.exists() and metadata.exists():
                previous_result = json.loads(metadata.read_text(encoding="utf-8"))
                if previous_result.get("event_id") == item["event_id"]:
                    previous_result["new_version"] = active.version
                    finish(db, item["event_id"], "accepted", previous_result)
                    continue
            finish(db, item["event_id"], "failed", detail | {"error": "interrupted"})
        last = db.execute(
            """SELECT finished_at, detail FROM training_event
            WHERE status IN ('accepted', 'rejected', 'failed')
            ORDER BY finished_at DESC LIMIT 1"""
        ).fetchone()
        waiting = db.execute(
            "SELECT * FROM training_event WHERE status='waiting' ORDER BY notified_at"
        ).fetchall()
    if not waiting or (last and time.time() - last["finished_at"] < cooldown):
        return None

    labels = store.labelled(active.version, 1000)
    rows, scenario = training_rows(labels)
    if len(rows) < minimum or scenario == "normal":
        return None
    event = next(
        (item for item in waiting
         if scenario != "concept-drift" or item["alert"] != "TaxiDataDrift"),
        None,
    )
    if event is None:
        return None
    watermark = max(row["sequence"] for row in rows)
    last_detail = json.loads(last["detail"] or "{}") if last else {}
    if (last_detail.get("previous_version") == active.version
            and watermark <= last_detail.get("watermark", 0)):
        return None
    if sum(row["actual_total_usd"] >= PRICE_THRESHOLD for row in rows) < 5:
        return None
    if sum(row["actual_total_usd"] < PRICE_THRESHOLD for row in rows) < 5:
        return None
    started = time.time()
    event_id = event["event_id"]
    detail = {
        "event_id": event_id, "alert": event["alert"], "scenario": scenario,
        "previous_version": active.version, "watermark": watermark, "size": len(rows),
        "started_at": started, "alert_received_at": event["notified_at"],
    }
    with closing(store.journal.connect()) as db, db:
        claim = db.execute(
            "UPDATE training_event SET status='running', detail=? "
            "WHERE event_id=? AND status='waiting'", (json.dumps(detail), event_id),
        )
        if claim.rowcount != 1:
            return None
    try:
        candidate, scores = fit_and_compare(active.models, rows)
        detail.update(scores)
        detail["duration_seconds"] = time.time() - started
        status = "rejected"
        if choose_candidate(scores["active"], scores["candidate"]):
            detail["new_version"] = registry.publish(candidate, detail, active.version)
            status = "accepted"
    except Exception:
        logger.exception("Training failed")
        detail.update(error="training_failed", duration_seconds=time.time() - started)
        status = "failed"
    with closing(store.journal.connect()) as db, db:
        finish(db, event_id, status, detail)
        db.execute(
            "UPDATE training_event SET status='coalesced', finished_at=? "
            "WHERE status='waiting' AND notified_at<=?", (time.time(), started),
        )
    return status


@asynccontextmanager
async def lifespan(app):
    path = Path(os.getenv("TAXI_JOURNAL", "var/inference.sqlite3"))
    app.state.store = LearningStore(Journal(path))
    registry = ModelRegistry(
        Path(os.getenv("TAXI_MODEL_DIR", "models")), path.parent / "trained"
    )
    minimum = max(24, int(os.getenv("TAXI_TRAIN_MIN", "120")))
    cooldown = max(1, int(os.getenv("TAXI_TRAIN_COOLDOWN", "120")))
    stop = asyncio.Event()

    async def work():
        while not stop.is_set():
            try:
                await asyncio.to_thread(tick, app.state.store, registry, minimum, cooldown)
            except Exception:
                logger.exception("Training worker could not check the queue")
            try:
                await asyncio.wait_for(stop.wait(), timeout=2)
            except TimeoutError:
                pass

    task = asyncio.create_task(work())
    try:
        yield
    finally:
        stop.set()
        await task


app = FastAPI(lifespan=lifespan)


@app.post("/alerts")
def webhook(body: dict, request: Request):
    alerts = body.get("alerts", [])
    return {"queued": receive(request.app.state.store, alerts if isinstance(alerts, list) else [])}


@app.get("/metrics")
def metrics(request: Request):
    registry = CollectorRegistry()
    runs = Gauge("taxi_training_runs", "Stored training events", ["status"], registry=registry)
    training = Gauge("taxi_training_running", "Training job running", registry=registry)
    comparison = Gauge(
        "taxi_training_comparison_rmse", "Latest holdout comparison", ["model"], registry=registry
    )
    with closing(request.app.state.store.journal.connect()) as db:
        rows = db.execute("SELECT status, COUNT(*) FROM training_event GROUP BY status").fetchall()
    counts = dict(map(tuple, rows))
    for status in ("waiting", "running", "accepted", "rejected", "failed"):
        runs.labels(status).set(counts.get(status, 0))
    training.set(counts.get("running", 0) > 0)
    for event in events(request.app.state.store):
        detail = event["detail"] or {}
        if "candidate" in detail:
            for model in ("active", "candidate"):
                comparison.labels(model).set(detail[model]["rmse"])
            break
    return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})
