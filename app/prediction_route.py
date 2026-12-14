import logging
import math
import sqlite3
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

from fastapi import Request
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

from src.data_validation import NUMERIC_INPUTS, PICKUP_DATETIME

logger = logging.getLogger(__name__)


def safe_inputs(body):
    if not isinstance(body, dict):
        return {}
    values = {}
    for key in NUMERIC_INPUTS:
        value = body.get(key)
        if key in body and (value is None or (
            type(value) in (int, float) and abs(value) <= 1e12 and math.isfinite(value)
        )):
            values[key] = value
    pickup = body.get(PICKUP_DATETIME)
    if isinstance(pickup, str) and len(pickup) <= 32:
        try:
            values[PICKUP_DATETIME] = datetime.fromisoformat(pickup).isoformat()
        except ValueError:
            pass
    return values


def validation_errors(exc):
    allowed = {*NUMERIC_INPUTS, PICKUP_DATETIME}
    return [
        {"code": error["type"], "field": next(
            (part for part in error["loc"][1:] if part in allowed), None
        )}
        for error in exc.errors()
    ]


class LoggedPrediction(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def route(request: Request):
            started = perf_counter()
            received = datetime.now(UTC).isoformat()
            request_id = str(uuid4())
            error = None
            try:
                response = await handler(request)
            except RequestValidationError as exc:
                request.state.inputs = safe_inputs(exc.body)
                error = validation_errors(exc)
                response = await request_validation_exception_handler(request, exc)
            except HTTPException as exc:
                error = [{"code": "model_unavailable" if exc.status_code == 503 else "http_error"}]
                response = await http_exception_handler(request, exc)
            except Exception:
                logger.exception("Prediction failed")
                error = [{"code": "inference_error"}]
                response = JSONResponse({"detail": "Prediction failed"}, status_code=500)

            state = request.app.state
            inputs = getattr(request.state, "inputs", {})
            duration = perf_counter() - started
            inference_seconds = getattr(request.state, "inference_seconds", None)
            version = getattr(request.state, "model_version", None)
            if version is None:
                active = await run_in_threadpool(state.registry.get)
                version = active.version if active else None
            try:
                await run_in_threadpool(
                    state.journal.append, request_id=request_id, received_at=received,
                    inputs=inputs, prediction=getattr(request.state, "prediction", None),
                    inference_seconds=inference_seconds, request_seconds=duration,
                    http_status=response.status_code,
                    model_version=version,
                    error=error,
                )
            except sqlite3.Error:
                logger.exception("Could not save request %s", request_id)
                response = JSONResponse({"detail": "Journal unavailable"}, status_code=503)
            state.telemetry.observe(response.status_code, duration, inference_seconds, inputs)
            response.headers["X-Request-ID"] = request_id
            return response

        return route
