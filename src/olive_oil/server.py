"""Local HTTP sidecar exposing GET /v1/health and POST /v1/check on 127.0.0.1."""

from __future__ import annotations

import uvicorn
from fastapi import FastAPI, HTTPException

from olive_oil.config import OliveOilConfig
from olive_oil.judge import CheckHandler, JudgeError
from olive_oil.schema import CheckRequest, CheckResponse, HealthResponse


def create_app(
    config: OliveOilConfig,
    *,
    handler: CheckHandler | None = None,
) -> FastAPI:
    """Create the FastAPI application backed by the shared CheckHandler."""
    active_handler = handler or CheckHandler(config)
    app = FastAPI(title="Olive Oil Merge-Check Sidecar", version="0.1.0")
    app.state.check_handler = active_handler

    @app.get("/v1/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            schema_version=1,
            backend=config.inference.backend,
            model=config.inference.model,
        )

    @app.post("/v1/check", response_model=CheckResponse)
    def check(request: CheckRequest) -> CheckResponse:
        try:
            return active_handler.check(request)
        except JudgeError as exc:
            raise HTTPException(
                status_code=502,
                detail={"error": exc.error_code, "message": str(exc)},
            ) from exc

    return app


def serve(
    config: OliveOilConfig,
    *,
    host: str | None = None,
    port: int | None = None,
) -> None:
    """Run the local HTTP sidecar server."""
    app = create_app(config)
    uvicorn.run(
        app,
        host=host or config.server.host,
        port=port if port is not None else config.server.port,
    )
