"""Prepares the store at startup, including the AI team's initial model file."""

import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import ValidationError

from app.config import Settings
from app.schemas import ModelBundle
from app.storage import FederatedStore

logger = logging.getLogger("uvicorn.error")

# The permission ends by itself, so a forgotten one cannot allow a later reset.
MAX_INSTALL_WINDOW = timedelta(hours=24)


class StartupError(RuntimeError):
    """The server must not start. The message is written for the operator."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build one JSON object, refusing repeated keys instead of keeping the last."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key '{key}'")
        result[key] = value
    return result


def _read_initial_model(settings: Settings) -> ModelBundle:
    """Read and check the model file. Raises ValueError if anything is wrong."""
    path = settings.initial_model_path
    try:
        content = path.read_bytes()
    except OSError as error:
        raise ValueError(f"{path} cannot be read ({error.strerror})") from None

    # Check the same bytes that are imported, before trusting anything in them.
    actual = hashlib.sha256(content).hexdigest()
    if settings.initial_model_sha256 not in (None, actual):
        raise ValueError(
            f"{path} is not the expected file. Its SHA-256 is {actual}, but it "
            f"must be {settings.initial_model_sha256}"
        )
    try:
        bundle = ModelBundle.model_validate_json(content)
    except ValidationError as error:
        problems = [
            f"{'.'.join(str(part) for part in problem['loc'])}: {problem['msg']}"
            for problem in error.errors()[:10]
        ]
        raise ValueError(f"{path} is invalid: {'; '.join(problems)}") from None
    # Pydantic silently keeps the last duplicate, so check the raw JSON too.
    json.loads(content, object_pairs_hook=_reject_duplicate_keys)
    return bundle


def prepare_storage(store: FederatedStore, settings: Settings) -> None:
    """Create the tables and make sure the right global model is stored."""
    if settings.production:
        _prepare_production(store, settings)
        return

    store.initialize()
    if store.get_state().bundle is not None:
        return
    # A development server still starts without a model. It then reports
    # MODEL_NOT_INITIALIZED instead of serving made-up weights.
    if not settings.initial_model_path.is_file():
        logger.warning(
            "No initial model at %s; model is not initialized.",
            settings.initial_model_path,
        )
        return
    try:
        store.set_initial_bundle(_read_initial_model(settings))
    except ValueError as error:
        logger.error("The initial model could not be loaded: %s", error)


def _prepare_production(store: FederatedStore, settings: Settings) -> None:
    """Stop the server if the database is not what this deployment expects.

    An empty database usually means that the wrong one is connected or that data was
    lost. Starting again at round 0 would hide that, so it needs a permission.
    """
    installation = store.get_installation()
    if installation == "damaged":
        raise StartupError(
            "The database has data from earlier rounds but no global model. Nothing "
            "was changed. Restore a backup; see DEPLOYMENT.md."
        )
    if installation == "empty":
        _check_install_permission(settings)
        try:
            bundle = _read_initial_model(settings)
        except ValueError as error:
            raise StartupError(
                f"The first installation was stopped, and nothing was changed: {error}"
            ) from None
        store.initialize()
        try:
            store.set_initial_bundle(bundle)
            logger.warning("First installation: the round 0 model was imported.")
        except ValueError:
            pass  # another server may have installed it first; checked below
    else:
        store.initialize()  # adds tables that a newer version needs

    state = store.get_state()
    if state.bundle is None:
        raise StartupError("The global model could not be installed.")
    logger.info("Global model ready. Current round: %d", state.current_round)


def _check_install_permission(settings: Settings) -> None:
    until = settings.first_install_until
    now = datetime.now(timezone.utc)
    if until is None:
        reason = "HOAXPROTEKT_FIRST_INSTALL_UNTIL is not set"
    elif until <= now:
        reason = "HOAXPROTEKT_FIRST_INSTALL_UNTIL is in the past"
    elif until > now + MAX_INSTALL_WINDOW:
        reason = "HOAXPROTEKT_FIRST_INSTALL_UNTIL is more than 24 hours ahead"
    else:
        return
    raise StartupError(
        "The database has no global model. Nothing was changed. If this deployment "
        "already had one, check the database URL or restore a backup. Only for the "
        f"very first installation, allow it as described in DEPLOYMENT.md ({reason})."
    )
