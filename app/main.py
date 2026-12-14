import asyncio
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
from app.feedback import FareFeedback, LearningStore
from app.journal import Journal
from app.model_registry import ModelRegistry
from app.prediction_route import LoggedPrediction
from app.schemas import HealthResponse, TaxiPrediction, TaxiRequest
from app.telemetry import Telemetry
from app.trainer import events

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
UNAVAILABLE_RESPONSE = {503: {"description": "Models unavailable"}}


def create_app(model_dir: Path | None = None, journal_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        directory = model_dir or Path(os.environ.get("TAXI_MODEL_DIR", DEFAULT_MODEL_DIR))
        state = app.state
        journal_file = journal_path or Path(os.getenv("TAXI_JOURNAL", "var/inference.sqlite3"))
        state.registry = ModelRegistry(directory, journal_file.parent / "trained")
        active = state.registry.get()
        state.models = active.models if active else None
        state.model_version = active.version if active else None
        state.journal = Journal(journal_file)
        state.learning = LearningStore(state.journal)
        state.quality = {"status": "insufficient_data", "size": 0}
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
        if request.app.state.registry.get() is None:
            response.status_code = 503
            return HealthResponse(status="unavailable", model_ready=False)
        return HealthResponse(status="ok", model_ready=True)

    @predictions.post("/predict", responses=UNAVAILABLE_RESPONSE)
    def predict(payload: TaxiRequest, request: Request) -> TaxiPrediction:
        request.state.inputs = payload.model_dump(mode="json")
        active = request.app.state.registry.get()
        if active is None:
            raise HTTPException(status_code=503, detail="Models unavailable")
        request.state.model_version = active.version
        started = perf_counter()
        try:
            request.state.prediction = active.models.predict(payload)
        finally:
            request.state.inference_seconds = perf_counter() - started
        return request.state.prediction

    @app.post("/feedback", status_code=201)
    def feedback(payload: FareFeedback, request: Request):
        outcome = request.app.state.learning.add_feedback(payload)
        if outcome != "recorded":
            code = 409 if outcome == "duplicate" else 404
            raise HTTPException(status_code=code, detail=outcome)
        return {"status": outcome}

    @app.get("/monitoring/quality")
    def quality(request: Request):
        return request.app.state.quality

    @app.get("/monitoring/training")
    def training(request: Request):
        active = request.app.state.registry.get()
        return {
            "active_version": active.version if active else None,
            "events": events(request.app.state.learning),
        }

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
        active = state.registry.get()
        rows = state.journal.read(
            state.config.window, model_version=active.version
        ) if active else []
        data = state.telemetry.render(
            rows, state.drift_status, active is not None, state.quality,
            active.version if active else None,
        )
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
