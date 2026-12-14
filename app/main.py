import asyncio
import hashlib
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST

from app.drift import DriftSettings, run_monitor
from app.inference import TaxiModels
from app.journal import Journal
from app.prediction_route import LoggedPrediction
from app.schemas import HealthResponse, TaxiPrediction, TaxiRequest
from app.telemetry import Telemetry

logger = logging.getLogger(__name__)
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
UNAVAILABLE_RESPONSE = {503: {"description": "Models unavailable"}}


def model_identifier(directory):
    digest = hashlib.sha256()
    for name in ("model_classification.joblib", "model_regression.joblib"):
        digest.update(hashlib.sha256((directory / name).read_bytes()).digest())
    return digest.hexdigest()[:16]


def create_app(model_dir: Path | None = None, journal_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        directory = model_dir or Path(os.environ.get("TAXI_MODEL_DIR", DEFAULT_MODEL_DIR))
        state = app.state
        state.models = None
        state.model_version = None
        try:
            state.models = TaxiModels.load(directory)
            state.model_version = model_identifier(directory)
        except Exception:
            state.models = None
            logger.exception("Could not load taxi models from %s", directory)

        journal_file = journal_path or Path(os.getenv("TAXI_JOURNAL", "var/inference.sqlite3"))
        state.journal = Journal(journal_file)
        state.report_path = journal_file.with_name("drift.html")
        state.telemetry = Telemetry()
        state.config = DriftSettings.from_env()
        reference = os.getenv("TAXI_REFERENCE_PATH")
        state.drift_status = {"status": "disabled" if not reference else "model_unavailable"}
        stop = asyncio.Event()
        worker = None
        if reference and state.models is not None:
            state.drift_status = {"status": "pending"}
            worker = asyncio.create_task(run_monitor(
                state, Path(reference), state.config, state.report_path, stop
            ))
        try:
            yield
        finally:
            stop.set()
            if worker:
                await worker

    app = FastAPI(title="NYC Yellow Taxi Inference", version="1.0.0", lifespan=lifespan)
    predictions = APIRouter(route_class=LoggedPrediction)

    @app.get("/")
    def index() -> dict[str, str]:
        return {"service": "NYC Yellow Taxi Inference", "health": "/health", "docs": "/docs"}

    @app.get("/health", responses={503: {"model": HealthResponse}})
    def health(request: Request, response: Response) -> HealthResponse:
        if request.app.state.models is None:
            response.status_code = 503
            return HealthResponse(status="unavailable", model_ready=False)
        return HealthResponse(status="ok", model_ready=True)

    @predictions.post("/predict", responses=UNAVAILABLE_RESPONSE)
    def predict(payload: TaxiRequest, request: Request) -> TaxiPrediction:
        request.state.inputs = payload.model_dump(mode="json")
        models = request.app.state.models
        if models is None:
            raise HTTPException(status_code=503, detail="Models unavailable")
        started = perf_counter()
        try:
            request.state.prediction = models.predict(payload)
        finally:
            request.state.inference_seconds = perf_counter() - started
        return request.state.prediction

    @app.get("/inference-logs")
    def logs(
        request: Request,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        before: Annotated[int | None, Query(ge=1)] = None,
    ):
        return {"records": request.app.state.journal.read(limit, before=before)}

    @app.get("/metrics", include_in_schema=False)
    def metrics(request: Request):
        state = request.app.state
        rows = state.journal.read(
            state.config.window, model_version=state.model_version
        ) if state.model_version else []
        data = state.telemetry.render(rows, state.drift_status, state.models is not None)
        return Response(data, headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.get("/monitoring/status")
    def drift_status(request: Request):
        return request.app.state.drift_status

    @app.get("/monitoring/report", response_class=FileResponse)
    def drift_report(request: Request):
        state = request.app.state
        if state.drift_status["status"] not in {"ready", "partial"}:
            raise HTTPException(status_code=404, detail="Drift report is not ready")
        return FileResponse(state.report_path, media_type="text/html")

    app.include_router(predictions)
    return app


app = create_app()
