"""Entry point of the Hoaxprotekt backend."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import API_VERSION, APP_DESCRIPTION, APP_NAME, Settings
from app.errors import register_error_handlers
from app.model_loader import load_initial_model
from app.routes import federated, model, system
from app.storage import FederatedStore


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Prepare storage when the server starts, not when the code is imported."""
    settings: Settings = app.state.settings
    store = FederatedStore(settings.database_path)
    store.initialize()
    load_initial_model(store, settings.initial_model_path)
    app.state.store = store
    yield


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
    register_error_handlers(app)
    app.include_router(system.router)
    app.include_router(model.router)
    app.include_router(federated.router)
    return app


app = create_app()
