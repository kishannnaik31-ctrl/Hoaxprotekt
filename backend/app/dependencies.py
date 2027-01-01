"""Shared objects that FastAPI passes into the routes."""

from typing import Annotated

from fastapi import Depends, Request

from app.config import Settings
from app.storage import FederatedStore


def _get_store(request: Request) -> FederatedStore:
    return request.app.state.store


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


StoreDep = Annotated[FederatedStore, Depends(_get_store)]
SettingsDep = Annotated[Settings, Depends(_get_settings)]
