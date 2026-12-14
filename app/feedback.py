from contextlib import closing
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.journal import Journal, decode_row

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    request_id TEXT PRIMARY KEY REFERENCES inference(request_id),
    actual_total_usd REAL NOT NULL,
    scenario TEXT NOT NULL,
    received_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS training_event (
    event_id TEXT PRIMARY KEY,
    alert TEXT NOT NULL,
    status TEXT NOT NULL,
    notified_at REAL NOT NULL,
    finished_at REAL,
    detail TEXT
);
"""


class FareFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: Annotated[str, Field(min_length=1, max_length=36)]
    actual_total_usd: Annotated[float, Field(gt=0, le=300, strict=True)]
    scenario: Literal["observed", "normal", "data-drift", "concept-drift"] = "observed"


class LearningStore:
    def __init__(self, journal: Journal):
        self.journal = journal
        with closing(journal.connect()) as db:
            db.executescript(SCHEMA)

    def add_feedback(self, item: FareFeedback):
        query = """
            INSERT OR IGNORE INTO feedback(request_id, actual_total_usd, scenario, received_at)
            SELECT request_id, ?, ?, ? FROM inference WHERE request_id = ? AND http_status = 200
        """
        with closing(self.journal.connect()) as db, db:
            result = db.execute(query, (
                item.actual_total_usd, item.scenario, datetime.now(UTC).isoformat(), item.request_id
            ))
            if result.rowcount:
                return "recorded"
            if db.execute(
                "SELECT 1 FROM feedback WHERE request_id = ?", (item.request_id,)
            ).fetchone():
                return "duplicate"
        return "missing"

    def labelled(self, version: str, limit: int, scenario: str | None = None):
        sql = """
            SELECT i.*, f.actual_total_usd, f.scenario
            FROM feedback AS f JOIN inference AS i USING(request_id)
            WHERE i.http_status = 200 AND i.model_version = ?
            AND (? IS NULL OR f.scenario = ?)
            ORDER BY f.received_at DESC LIMIT ?
        """
        with closing(self.journal.connect()) as db:
            rows = db.execute(sql, (version, scenario, scenario, limit)).fetchall()
        return [decode_row(row) for row in rows]
