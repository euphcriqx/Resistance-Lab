"""FastAPI application entry point for Resistance Lab."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

print("[startup] Loading FastAPI and application dependencies", flush=True)
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import FRONTEND_DIST, resolve_db_path
from .database import Database
from .errors import AppError
from .routers import datasets, models, system

print("[startup] Application dependencies loaded", flush=True)
logger = logging.getLogger("resistance_lab")


def create_app(db_path: str | Path | None = None) -> FastAPI:
    print("[startup] Initializing database", flush=True)
    database = Database(Path(db_path) if db_path is not None else resolve_db_path())
    print("[startup] Database initialized; configuring API", flush=True)
    app = FastAPI(
        title="Resistance Lab API",
        version="1.0.0",
        description=(
            "Research API for simulated DC circuit measurements, Scikit-learn "
            "classifier training, grouped held-out evaluation, and decision-tree experiments."
        ),
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    app.state.db = database

    configured_origins = os.environ.get("RESISTANCE_LAB_CORS_ORIGINS")
    allowed_origins = (
        [origin.strip() for origin in configured_origins.split(",") if origin.strip()]
        if configured_origins
        else ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        payload: dict[str, Any] = {"detail": exc.message}
        if exc.details is not None:
            payload["errors"] = exc.details
        return JSONResponse(status_code=exc.status_code, content=jsonable_encoder(payload))

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": jsonable_encoder(exc.errors())},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error", exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    app.include_router(system.router, prefix="/api", tags=["system"])
    app.include_router(datasets.router, prefix="/api", tags=["datasets"])
    app.include_router(models.router, prefix="/api", tags=["models"])

    dist = FRONTEND_DIST
    index_file = dist / "index.html"
    if index_file.is_file():
        assets_dir = dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/", include_in_schema=False)
        def serve_root() -> FileResponse:
            return FileResponse(index_file)

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> Any:
            if full_path == "api" or full_path.startswith("api/"):
                raise AppError(404, "API route not found.")
            candidate = (dist / full_path).resolve()
            try:
                candidate.relative_to(dist.resolve())
            except ValueError:
                raise AppError(404, "Not found.") from None
            if candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(index_file)
    else:

        @app.get("/", include_in_schema=False)
        def frontend_not_built() -> HTMLResponse:
            return HTMLResponse(
                "<!doctype html><html><body style='font-family:system-ui;padding:32px'>"
                "<h1>Resistance Lab API is running</h1>"
                "<p>The React frontend has not been built yet. Run "
                "<code>npm install &amp;&amp; npm run build</code> in <code>frontend/</code>, "
                "then reload this page. API docs are at <a href='/api/docs'>/api/docs</a>.</p>"
                "</body></html>"
            )

    return app


app = create_app()
print("[startup] API configured; waiting for server startup", flush=True)
