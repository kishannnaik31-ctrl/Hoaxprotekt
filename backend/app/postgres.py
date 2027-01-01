"""PostgreSQL storage, used when a database URL is set.

All rules are in FederatedStore. This file only replaces how it connects, locks
and creates the tables, so both databases always behave the same.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Literal

import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg_pool import ConnectionPool, PoolTimeout

from app.config import MODEL_ID
from app.storage import INSERT_FIRST_STATE, SCHEMA, FederatedStore

# The same tables with PostgreSQL's type names. The model stays TEXT, because JSONB
# would not keep it exactly as it was saved.
POSTGRES_SCHEMA = (
    SCHEMA.replace("INTEGER", "BIGINT")
    .replace("BLOB", "BYTEA")
    .replace("REAL", "DOUBLE PRECISION")
)

# How long to wait for the database or for another write before giving up.
TIMEOUT_SECONDS = 10
MAX_CONNECTIONS = 5

# Any fixed number works. It stops two servers creating the tables together.
SETUP_LOCK_ID = 20490001


class _Connection:
    """Lets the shared SQL, which uses SQLite's ? placeholders, run here."""

    def __init__(self, connection: psycopg.Connection) -> None:
        self._connection = connection

    def execute(self, sql: str, parameters: Sequence[Any] = ()) -> psycopg.Cursor:
        return self._connection.execute(sql.replace("?", "%s"), parameters or None)


class PostgresStore(FederatedStore):
    """Reads and writes federated learning data in PostgreSQL."""

    def __init__(self, database_url: str) -> None:
        try:
            conninfo_to_dict(database_url)
        except psycopg.Error:
            # The original error can repeat parts of the URL, which has a password.
            raise ValueError("the PostgreSQL URL is not valid") from None
        self._pool = ConnectionPool(
            database_url,
            min_size=1,
            max_size=MAX_CONNECTIONS,
            timeout=TIMEOUT_SECONDS,
            open=False,
            # Replace connections that broke, for example in a database restart.
            check=ConnectionPool.check_connection,
            # The pool waits longer after each failure. This keeps the waits short,
            # so that it connects again soon after a long database outage.
            reconnect_timeout=TIMEOUT_SECONDS,
            kwargs={
                "connect_timeout": TIMEOUT_SECONDS,
                "tcp_user_timeout": TIMEOUT_SECONDS * 1000,  # only works on Linux
                "prepare_threshold": None,  # also works behind a connection pooler
            },
        )

    @contextmanager
    def _connection(self) -> Iterator[_Connection]:
        # The pool commits at the end, or rolls back after an exception.
        with self._pool.connection() as connection:
            yield _Connection(connection)

    @contextmanager
    def _write_transaction(self) -> Iterator[_Connection]:
        """Run statements atomically, one write at a time.

        Locking the model_state row first does the same as BEGIN IMMEDIATE in
        SQLite: updates and aggregations wait for each other, even on different
        servers. Every later statement then sees what the previous write saved.
        Reads do not wait.
        """
        with self._connection() as connection:
            connection.execute(f"SET LOCAL lock_timeout = '{TIMEOUT_SECONDS}s'")
            connection.execute("SELECT id FROM model_state WHERE id = 1 FOR UPDATE")
            yield connection

    def _open(self) -> None:
        """Connect to the server. Does nothing if that already happened."""
        try:
            self._pool.open(wait=True, timeout=TIMEOUT_SECONDS)
        except PoolTimeout:
            raise ConnectionError(
                "PostgreSQL cannot be reached. Check HOAXPROTEKT_DATABASE_URL and "
                "that the database is running"
            ) from None

    def get_installation(self) -> Literal["empty", "installed", "damaged"]:
        self._open()
        with self._connection() as connection:

            def read(table: str, sql: str) -> tuple | None:
                """Return the first row, or None if there is no such table or row."""
                (found,) = connection.execute(
                    "SELECT to_regclass(?) IS NOT NULL", (table,)
                ).fetchone()
                return connection.execute(sql).fetchone() if found else None

            state = read(
                "model_state",
                "SELECT bundle_json IS NOT NULL, current_round FROM model_state",
            )
            if state and state[0]:
                return "installed"
            has_history = (
                (state and state[1] > 0)
                or read("aggregations", "SELECT 1 FROM aggregations LIMIT 1")
                or read("model_updates", "SELECT 1 FROM model_updates LIMIT 1")
            )
        return "damaged" if has_history else "empty"

    def initialize(self) -> None:
        self._open()
        with self._connection() as connection:
            connection.execute("SELECT pg_advisory_xact_lock(?)", (SETUP_LOCK_ID,))
            connection.execute(POSTGRES_SCHEMA)
            connection.execute(INSERT_FIRST_STATE, (MODEL_ID,))

    def close(self) -> None:
        self._pool.close()
