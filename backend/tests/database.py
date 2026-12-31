"""Direct access to the test database, to check what the backend really stored.

The tests use SQLite. If HOAXPROTEKT_TEST_DATABASE_URL is set, the same tests use
that PostgreSQL server instead.
"""

import os
import sqlite3
from contextlib import closing

import psycopg

POSTGRES_URL = os.environ.get("HOAXPROTEKT_TEST_DATABASE_URL")
DatabaseError = psycopg.Error if POSTGRES_URL else sqlite3.Error


def connect(settings):
    """Open a connection where each statement is saved unless BEGIN was used."""
    if settings.database_url:
        return psycopg.connect(settings.database_url, autocommit=True)
    return sqlite3.connect(settings.database_path, isolation_level=None)


def run_sql(settings, sql, parameters=()):
    """Run one statement on the test database and return all rows."""
    if settings.database_url:
        sql = sql.replace("?", "%s")
    with closing(connect(settings)) as connection:
        cursor = connection.execute(sql, parameters or ())
        return cursor.fetchall() if cursor.description else []
