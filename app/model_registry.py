import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from uuid import uuid4

import joblib

from app.inference import TaxiModels

logger = logging.getLogger(__name__)
ARTIFACTS = ("model_classification.joblib", "model_regression.joblib")


@dataclass(frozen=True)
class ModelVersion:
    version: str
    models: TaxiModels
    quality: dict | None


def model_identifier(directory):
    digest = hashlib.sha256()
    for name in ARTIFACTS:
        digest.update(hashlib.sha256((directory / name).read_bytes()).digest())
    return digest.hexdigest()[:16]


class ModelRegistry:
    def __init__(self, packaged: Path, storage: Path):
        self.packaged = packaged
        self.storage = storage
        self.pointer = storage / "active.json"
        self.lock = Lock()
        self.current = None
        self.revision = None

    def get(self):
        with self.lock:
            try:
                payload = self.pointer.read_text(encoding="utf-8")
            except FileNotFoundError:
                payload = ""
            if payload == self.revision:
                return self.current
            pointer = {}
            try:
                pointer = json.loads(payload) if payload else {}
                if not isinstance(pointer, dict):
                    pointer = {}
            except ValueError:
                logger.warning("Invalid model pointer")
            for version in (pointer.get("active"), pointer.get("previous"), None):
                if version is not None and (not isinstance(version, str) or not valid_id(version)):
                    continue
                try:
                    path = self.storage / version if version else self.packaged
                    models = TaxiModels.load(path)
                    quality = json.loads(
                        (path / "training.json").read_text(encoding="utf-8")
                    )["candidate"] if version else None
                    self.current = ModelVersion(version or model_identifier(path), models, quality)
                    self.revision = payload
                    return self.current
                except (OSError, ValueError, TypeError, KeyError, EOFError):
                    logger.warning("Model could not be loaded: %s", version or "packaged")
            self.revision = payload
            return self.current

    def publish(self, models, metadata, previous):
        self.storage.mkdir(parents=True, exist_ok=True)
        version = uuid4().hex
        directory = self.storage / version
        directory.mkdir()
        for model, artifact in zip((models.classifier, models.regressor), ARTIFACTS, strict=True):
            joblib.dump(model, directory / artifact, compress=3)
        (directory / "training.json").write_text(json.dumps(metadata), encoding="utf-8")
        TaxiModels.load(directory)
        previous = previous if valid_id(previous) else None
        atomic_json(self.pointer, {"active": version, "previous": previous})
        return version


def valid_id(value):
    return (
        isinstance(value, str) and len(value) == 32
        and all(c in '0123456789abcdef' for c in value)
    )


def atomic_json(path, value):
    temporary = path.with_name(path.name + "." + uuid4().hex)
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
