"""Entry point of the Hoaxprotekt backend."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import API_VERSION, APP_DESCRIPTION, APP_NAME, Settings
from app.errors import register_error_handlers
from app.health import HealthCheck
from app.model_loader import prepare_storage
from app.routes import federated, model, system
from app.security import RateLimiter
from app.storage import open_store

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Prepare storage when the server starts, not when the code is imported."""
    settings: Settings = app.state.settings
    if not settings.client_tokens:
        logger.warning(
            "HOAXPROTEKT_CLIENT_TOKENS is not set: every update will be refused."
        )
    if not settings.operator_token_hashes:
        logger.warning("No operator token is set: aggregation will be refused.")
    logger.info(
        "Environment: %s. Storage: %s.",
        "production" if settings.production else "development",
        "PostgreSQL" if settings.database_url else "SQLite",
    )
    store = open_store(settings)
    try:
        prepare_storage(store, settings)
        app.state.store = store
        yield
    finally:
        store.close()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application. Tests pass settings that use temporary storage."""
    app = FastAPI(
        title=APP_NAME,
        description=APP_DESCRIPTION,
        version=API_VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )
    app.state.settings = settings or Settings.from_env()
    app.state.rate_limiter = RateLimiter()
    app.state.health_check = HealthCheck()
    register_error_handlers(app)
    app.include_router(system.router)
    app.include_router(model.router)
    app.include_router(federated.router)
    return app


app = create_app()
