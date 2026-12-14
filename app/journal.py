import json
import sqlite3
from contextlib import closing
from pathlib import Path

from app.schemas import TaxiPrediction

SCHEMA = """
CREATE TABLE IF NOT EXISTS inference (
    sequence INTEGER PRIMARY KEY,
    request_id TEXT NOT NULL UNIQUE,
    received_at TEXT NOT NULL,
    inputs TEXT NOT NULL,
    predicted_total_usd REAL,
    expensive_trip INTEGER,
    expensive_trip_probability REAL,
    inference_seconds REAL,
    request_seconds REAL NOT NULL,
    http_status INTEGER NOT NULL,
    model_version TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS inference_model_window
ON inference(model_version, sequence DESC) WHERE http_status = 200;
"""


class Journal:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(SCHEMA)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def append(
        self, *, request_id, received_at, inputs, prediction: TaxiPrediction | None,
        inference_seconds, request_seconds, http_status, model_version, error,
    ):
        with closing(self.connect()) as db, db:
            db.execute(
                """INSERT INTO inference (
                    request_id, received_at, inputs, predicted_total_usd, expensive_trip,
                    expensive_trip_probability, inference_seconds, request_seconds, http_status,
                    model_version, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    request_id, received_at, json.dumps(inputs, allow_nan=False),
                    prediction.predicted_total_usd if prediction else None,
                    prediction.expensive_trip if prediction else None,
                    prediction.expensive_trip_probability if prediction else None,
                    inference_seconds, request_seconds, http_status, model_version,
                    json.dumps(error) if error else None,
                ),
            )

    def read(self, limit: int, *, before: int | None = None, model_version: str | None = None):
        sql = "SELECT * FROM inference WHERE 1 = 1"
        params = []
        if before is not None:
            sql += " AND sequence < ?"
            params.append(before)
        if model_version is not None:
            sql += " AND http_status = 200 AND model_version = ?"
            params.append(model_version)
        sql += " ORDER BY sequence DESC LIMIT ?"
        with closing(self.connect()) as db:
            rows = db.execute(sql, [*params, limit]).fetchall()
        return [decode_row(row) for row in rows]


def decode_row(row):
    record = dict(row)
    record["inputs"] = json.loads(row["inputs"])
    record["error"] = json.loads(row["error"]) if row["error"] else None
    if row["expensive_trip"] is not None:
        record["expensive_trip"] = bool(row["expensive_trip"])
    return record
