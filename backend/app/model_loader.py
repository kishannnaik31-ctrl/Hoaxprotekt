"""Loads the AI team's initial model file into the store at startup."""

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.schemas import ModelBundle
from app.storage import FederatedStore

logger = logging.getLogger(__name__)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build one JSON object, refusing repeated keys instead of keeping the last."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key '{key}'")
        result[key] = value
    return result


def load_initial_model(store: FederatedStore, path: Path) -> None:
    """Import the initial bundle if the store has no model yet.

    A missing or invalid file is logged and the server still starts: it then
    reports MODEL_NOT_INITIALIZED instead of serving made-up weights.
    """
    if store.get_state().bundle is not None:
        return
    if not path.is_file():
        logger.warning("No initial model at %s; model is not initialized.", path)
        return

    try:
        content = path.read_bytes()
        bundle = ModelBundle.model_validate_json(content)
        # Pydantic silently keeps the last duplicate, so check the raw JSON too.
        json.loads(content, object_pairs_hook=_reject_duplicate_keys)
        store.set_initial_bundle(bundle)
    except ValidationError as error:
        problems = [
            f"{'.'.join(str(part) for part in problem['loc'])}: {problem['msg']}"
            for problem in error.errors()[:10]
        ]
        logger.error("Initial model %s is invalid: %s", path, "; ".join(problems))
    except (OSError, ValueError) as error:
        logger.error("Initial model %s could not be loaded: %s", path, error)
