import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response

from app.inference import TaxiModels
from app.schemas import HealthResponse, TaxiPrediction, TaxiRequest

logger = logging.getLogger(__name__)
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
UNAVAILABLE_RESPONSE = {503: {"description": "Models unavailable"}}


def create_app(model_dir: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        directory = model_dir or Path(os.environ.get("TAXI_MODEL_DIR", DEFAULT_MODEL_DIR))
        app.state.models = None
        try:
            app.state.models = TaxiModels.load(directory)
        except Exception:
            logger.exception("Could not load taxi models from %s", directory)
        yield

    app = FastAPI(title="NYC Yellow Taxi Inference", version="1.0.0", lifespan=lifespan)

    @app.get("/")
    def index() -> dict[str, str]:
        return {"service": "NYC Yellow Taxi Inference", "health": "/health", "docs": "/docs"}

    @app.get("/health", responses={503: {"model": HealthResponse}})
    def health(request: Request, response: Response) -> HealthResponse:
        if request.app.state.models is None:
            response.status_code = 503
            return HealthResponse(status="unavailable", model_ready=False)
        return HealthResponse(status="ok", model_ready=True)

    @app.post("/predict", responses=UNAVAILABLE_RESPONSE)
    def predict(payload: TaxiRequest, request: Request) -> TaxiPrediction:
        models = request.app.state.models
        if models is None:
            raise HTTPException(status_code=503, detail="Models unavailable")
        return models.predict(payload)

    return app


app = create_app()
