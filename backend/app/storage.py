"""Storage for the model state and the queued updates, in SQLite by default.

The single row in ``model_state`` is the only source of the active round. Every
endpoint reads it from here.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np

from app.aggregation import ClientWeights, federated_average
from app.config import (
    FEATURE_DIMENSION,
    FEATURE_SPEC_VERSION,
    FORMAT_VERSION,
    MODEL_ID,
    Settings,
)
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

-- One row per finished round, with the global model that was active in it.
-- Client IDs and individual weights are never stored here.
CREATE TABLE IF NOT EXISTS aggregations (
    round                INTEGER PRIMARY KEY CHECK (round >= 0),
    previous_bundle_json TEXT    NOT NULL,
    client_count         INTEGER NOT NULL,
    total_examples       INTEGER NOT NULL,
    completed_at         TEXT    NOT NULL
);
"""

INSERT_FIRST_STATE = (
    "INSERT INTO model_state (id, model_id, current_round) VALUES (1, ?, 0) "
    "ON CONFLICT (id) DO NOTHING"
)


@dataclass(frozen=True)
class ModelState:
    """The active round and its global model, if one has been provided."""

    current_round: int
    bundle: ModelBundle | None


@dataclass(frozen=True)
class AggregationResult:
    """Summary of a finished round. It holds no client IDs or weights."""

    aggregated_round: int
    current_round: int
    client_count: int
    total_examples: int


class FederatedStore:
    """Reads and writes federated learning data in one SQLite file.

    PostgresStore changes only the connection handling, so the SQL below must work
    in both databases.
    """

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
            # Overwrite deleted updates with zeros inside the database file.
            connection.execute("PRAGMA secure_delete = ON")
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
            connection.execute(INSERT_FIRST_STATE, (MODEL_ID,))

    def close(self) -> None:
        """Release connections. SQLite ones are already closed after each use."""

    def check(self) -> None:
        """Raise an exception if the database cannot be read."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT current_round FROM model_state WHERE id = 1"
            ).fetchone()
        if row is None:
            raise RuntimeError("the model state is missing")

    def get_installation(self) -> Literal["empty", "installed", "damaged"]:
        """Describe an existing database without changing it.

        Only production needs this, and production always uses PostgreSQL.
        """
        raise NotImplementedError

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
        """Store the first global model.

        An existing model is never replaced, and a database that already has
        updates or finished rounds never gets a first model.
        """
        with self._write_transaction() as connection:
            stored = connection.execute(
                "UPDATE model_state SET bundle_json = ? "
                "WHERE id = 1 AND bundle_json IS NULL AND current_round = ? "
                "AND NOT EXISTS (SELECT 1 FROM aggregations) "
                "AND NOT EXISTS (SELECT 1 FROM model_updates)",
                (
                    bundle.model_dump_json(exclude_unset=True),
                    bundle.metadata.round,
                ),
            ).rowcount
        if stored != 1:
            raise ValueError(
                "the database already has a model or other data, or the bundle is "
                "for a different round"
            )

    def get_queue_status(self) -> tuple[int, int]:
        """Return the active round and how many updates are waiting for it."""
        with self._connection() as connection:
            return connection.execute(
                "SELECT s.current_round, COUNT(u.update_id) "
                "FROM model_state AS s LEFT JOIN model_updates AS u "
                "ON u.model_id = s.model_id AND u.round = s.current_round "
                "WHERE s.id = 1 GROUP BY s.current_round"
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

    def aggregate_round(
        self, round_number: int, *, min_clients: int, max_abs_weight: float
    ) -> AggregationResult:
        """Average a round's updates and publish the next global model.

        Everything happens in one transaction: checking, averaging, saving the
        previous model, publishing, verifying and deleting the updates. If any
        step fails, the old model and all updates stay exactly as they were.
        """
        with self._write_transaction() as connection:
            current_round, previous_json = connection.execute(
                "SELECT current_round, bundle_json FROM model_state WHERE id = 1"
            ).fetchone()
            if previous_json is None:
                raise model_not_initialized()
            rounds = {"submitted_round": round_number, "current_round": current_round}
            if round_number < current_round:
                raise ApiError(
                    409, "STALE_ROUND", "This round has already ended.", **rounds
                )
            if round_number > current_round:
                raise ApiError(
                    409, "FUTURE_ROUND", "This round has not started.", **rounds
                )

            rows = connection.execute(
                "SELECT client_id, num_examples, format_version, "
                "feature_spec_version, kernel, bias "
                "FROM model_updates WHERE model_id = ? AND round = ?",
                (MODEL_ID, current_round),
            ).fetchall()
            if len(rows) < min_clients:
                raise ApiError(
                    409,
                    "NOT_ENOUGH_UPDATES",
                    "This round does not have enough updates yet. "
                    "The queued updates were kept.",
                    pending_updates=len(rows),
                    required_updates=min_clients,
                )

            updates = [_read_client_weights(row, max_abs_weight) for row in rows]
            total_examples = sum(update.num_examples for update in updates)
            kernel, bias = federated_average(updates)

            previous = ModelBundle.model_validate_json(previous_json)
            if previous.metadata.round != current_round:
                raise ValueError("the stored model is for a different round")
            new_round = current_round + 1
            # Everything else, including the threshold, comes from the old model.
            published = ModelBundle.model_validate(
                previous.model_dump(exclude_unset=True)
                | {
                    "weights": {"kernel": kernel.tolist(), "bias": bias},
                    "metadata": {
                        "round": new_round,
                        "created_by": "fedavg",
                        "notes": f"FedAvg of {len(rows)} client updates "
                        f"from round {current_round}",
                    },
                }
            )

            connection.execute(
                "INSERT INTO aggregations VALUES (?, ?, ?, ?, ?)",
                (
                    current_round,
                    previous_json,
                    len(rows),
                    total_examples,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            connection.execute(
                "UPDATE model_state SET current_round = ?, bundle_json = ? "
                "WHERE id = 1",
                (new_round, published.model_dump_json(exclude_unset=True)),
            )

            # Verify what was really stored before deleting the updates.
            stored_round, stored_json, saved_json = connection.execute(
                "SELECT s.current_round, s.bundle_json, a.previous_bundle_json "
                "FROM model_state AS s JOIN aggregations AS a ON a.round = ? "
                "WHERE s.id = 1",
                (current_round,),
            ).fetchone()
            if (
                stored_round != new_round
                or ModelBundle.model_validate_json(stored_json) != published
                or saved_json != previous_json
            ):
                raise RuntimeError("the published model could not be verified")

            deleted = connection.execute(
                "DELETE FROM model_updates WHERE model_id = ? AND round = ?",
                (MODEL_ID, current_round),
            ).rowcount
            if deleted != len(rows):
                raise RuntimeError("not every aggregated update was deleted")

        return AggregationResult(
            aggregated_round=current_round,
            current_round=new_round,
            client_count=len(rows),
            total_examples=total_examples,
        )


def _read_client_weights(row: tuple, max_abs_weight: float) -> ClientWeights:
    """Check a stored update again. A damaged one stops the whole aggregation."""
    client_id, num_examples, format_version, feature_spec_version, kernel, bias = row
    if (format_version, feature_spec_version) != (FORMAT_VERSION, FEATURE_SPEC_VERSION):
        raise ValueError("a stored update has an unsupported version")
    if len(kernel) != FEATURE_DIMENSION * 4:  # float32
        raise ValueError("a stored update has the wrong number of weights")
    values = np.frombuffer(kernel, dtype="<f4")
    # Written so that NaN also fails.
    if not (np.abs(values).max() <= max_abs_weight and abs(bias) <= max_abs_weight):
        raise ValueError("a stored update has a weight outside the allowed range")
    return ClientWeights(client_id, num_examples, values, bias)


def open_store(settings: Settings) -> FederatedStore:
    """Return PostgreSQL storage if a database URL is set, otherwise SQLite."""
    if settings.database_url:
        from app.postgres import PostgresStore  # imports this module

        return PostgresStore(settings.database_url)
    return FederatedStore(settings.database_path)
