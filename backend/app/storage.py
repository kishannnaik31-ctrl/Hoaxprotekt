"""SQLite storage for the model state and the queued updates.

The single row in ``model_state`` is the only source of the active round. Every
endpoint reads it from here.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from app.config import MODEL_ID
from app.errors import ApiError, model_not_initialized
from app.schemas import ModelBundle, UpdateRequest

SCHEMA = """
CREATE TABLE IF NOT EXISTS model_state (
    id            INTEGER PRIMARY KEY CHECK (id = 1),
    model_id      TEXT    NOT NULL,
    current_round INTEGER NOT NULL CHECK (current_round >= 0),
    bundle_json   TEXT
);

CREATE TABLE IF NOT EXISTS model_updates (
    update_id            TEXT    PRIMARY KEY,
    model_id             TEXT    NOT NULL,
    round                INTEGER NOT NULL,
    client_id            TEXT    NOT NULL,
    num_examples         INTEGER NOT NULL CHECK (num_examples > 0),
    format_version       INTEGER NOT NULL,
    feature_spec_version TEXT    NOT NULL,
    kernel               BLOB    NOT NULL,
    bias                 REAL    NOT NULL,
    received_at          TEXT    NOT NULL,
    UNIQUE (model_id, round, client_id)
);
"""


@dataclass(frozen=True)
class ModelState:
    """The active round and its global model, if one has been provided."""

    current_round: int
    bundle: ModelBundle | None


class FederatedStore:
    """Reads and writes federated learning data in one SQLite file."""

    def __init__(self, database_path: Path) -> None:
        self._path = database_path

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Open a connection without a write lock. Enough for a single SELECT."""
        connection = sqlite3.connect(self._path, timeout=10, isolation_level=None)
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def _write_transaction(self) -> Iterator[sqlite3.Connection]:
        """Run statements atomically, holding the write lock from the start."""
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.execute("ROLLBACK")
                raise
            connection.execute("COMMIT")

    def initialize(self) -> None:
        """Create the tables and start at round 0, keeping any existing data."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(SCHEMA)
        with self._write_transaction() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO model_state (id, model_id, current_round) "
                "VALUES (1, ?, 0)",
                (MODEL_ID,),
            )

    def get_state(self) -> ModelState:
        with self._connection() as connection:
            current_round, bundle_json = connection.execute(
                "SELECT current_round, bundle_json FROM model_state WHERE id = 1"
            ).fetchone()
        bundle = (
            ModelBundle.model_validate_json(bundle_json)
            if bundle_json is not None
            else None
        )
        return ModelState(current_round=current_round, bundle=bundle)

    def set_initial_bundle(self, bundle: ModelBundle) -> None:
        """Store the first global model. An existing model is never replaced."""
        with self._write_transaction() as connection:
            stored = connection.execute(
                "UPDATE model_state SET bundle_json = ? "
                "WHERE id = 1 AND bundle_json IS NULL AND current_round = ?",
                (
                    bundle.model_dump_json(exclude_unset=True),
                    bundle.metadata.round,
                ),
            ).rowcount
        if stored != 1:
            raise ValueError(
                "a model is already stored, or the bundle is for a different round"
            )

    def get_queue_status(self) -> tuple[int, int]:
        """Return the active round and how many updates are waiting for it."""
        with self._connection() as connection:
            return connection.execute(
                "SELECT s.current_round, COUNT(u.update_id) "
                "FROM model_state AS s LEFT JOIN model_updates AS u "
                "ON u.model_id = s.model_id AND u.round = s.current_round "
                "WHERE s.id = 1"
            ).fetchone()

    def queue_update(self, update: UpdateRequest) -> str:
        """Save an update for the active round and return its new ID.

        The model and round checks share one transaction with the insert, so
        neither can change in between. The UNIQUE constraint stops duplicates even
        when two identical requests arrive together.
        """
        update_id = str(uuid4())
        kernel = np.asarray(update.weights.kernel, dtype="<f4").tobytes()
        bias = float(np.float32(update.weights.bias))

        with self._write_transaction() as connection:
            current_round, has_model = connection.execute(
                "SELECT current_round, bundle_json IS NOT NULL "
                "FROM model_state WHERE id = 1"
            ).fetchone()
            if not has_model:
                # Averaging only makes sense if clients trained from one model.
                raise model_not_initialized()
            rounds = {"submitted_round": update.round, "current_round": current_round}

            if update.round < current_round:
                raise ApiError(
                    409,
                    "STALE_ROUND",
                    "This update is for a round that has ended. Download the "
                    "current model and train again.",
                    **rounds,
                )
            if update.round > current_round:
                raise ApiError(
                    409,
                    "FUTURE_ROUND",
                    "This update is for a round that has not started.",
                    **rounds,
                )

            inserted = connection.execute(
                "INSERT INTO model_updates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (model_id, round, client_id) DO NOTHING",
                (
                    update_id,
                    update.model_id,
                    update.round,
                    update.client_id,
                    update.num_examples,
                    update.format_version,
                    update.feature_spec_version,
                    kernel,
                    bias,
                    datetime.now(timezone.utc).isoformat(),
                ),
            ).rowcount
            if inserted != 1:
                raise ApiError(
                    409,
                    "DUPLICATE_UPDATE",
                    "This client has already submitted an update for this round. "
                    "The first update was kept.",
                    **rounds,
                )
        return update_id
