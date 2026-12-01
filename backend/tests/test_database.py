
"""Tests for local and cloud database operations."""

from unittest.mock import MagicMock

import pytest

import database


@pytest.fixture
def sqlite_db(tmp_path, monkeypatch):
    """Configure an isolated SQLite database."""

    monkeypatch.setattr(
        database, "DATABASE_BACKEND", "sqlite"
    )

    monkeypatch.setattr(
        database, "DB_PATH", tmp_path / "test.db"
    )

    database.initialize_database()


def test_sqlite_initialization(sqlite_db):
    """Verify that both required tables exist."""

    with database.db_connection() as conn:
        rows = database.fetch_all(
            conn,
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """,
        )

    tables = {row["name"] for row in rows}

    assert "checkins" in tables
    assert "checkin_images" in tables


def test_sqlite_helpers(sqlite_db):
    """Verify common SQL execution and retrieval."""

    with database.db_connection() as conn:
        database.execute_sql(
            conn,
            """
            INSERT INTO checkins (
                puppy_id,
                observation_date
            )
            VALUES (:puppy_id, :observation_date)
            """,
            {
                "puppy_id": "test-puppy",
                "observation_date": "2026-11-30",
            },
        )

        row = database.fetch_one(
            conn,
            "SELECT puppy_id FROM checkins",
        )

        assert row["puppy_id"] == "test-puppy"

        rows = database.fetch_all(
            conn,
            "SELECT puppy_id FROM checkins",
        )

        assert len(rows) == 1


def test_fetch_one_missing_record(sqlite_db):
    """Return None when no matching record exists."""

    with database.db_connection() as conn:
        row = database.fetch_one(
            conn,
            """
            SELECT *
            FROM checkins
            WHERE puppy_id = :puppy_id
            """,
            {"puppy_id": "missing-puppy"},
        )

    assert row is None


def test_fetch_all_empty(sqlite_db):
    """Return an empty list when no records exist."""

    with database.db_connection() as conn:
        rows = database.fetch_all(
            conn,
            "SELECT * FROM checkins",
        )

    assert rows == []


def test_postgresql_connection(monkeypatch):
    """Use the SQLAlchemy transaction context in cloud mode."""

    monkeypatch.setattr(
        database, "DATABASE_BACKEND", "postgresql"
    )

    mock_engine = MagicMock()
    mock_conn = MagicMock()

    mock_engine.begin.return_value.__enter__.return_value = (
        mock_conn
    )

    monkeypatch.setattr(
        database,
        "get_cloud_sql_engine",
        lambda: mock_engine,
    )

    with database.db_connection() as conn:
        assert conn is mock_conn

    mock_engine.begin.assert_called_once()


def test_postgresql_execute_sql(monkeypatch):
    """Use SQLAlchemy text statements in PostgreSQL mode."""

    monkeypatch.setattr(
        database, "DATABASE_BACKEND", "postgresql"
    )

    mock_conn = MagicMock()

    database.execute_sql(
        mock_conn,
        "SELECT :value AS number",
        {"value": 123},
    )

    mock_conn.execute.assert_called_once()

    statement, params = mock_conn.execute.call_args.args

    assert str(statement) == "SELECT :value AS number"
    assert params == {"value": 123}


def test_postgresql_fetch_one(monkeypatch):
    """Convert a SQLAlchemy mapping row into a dictionary."""

    monkeypatch.setattr(
        database, "DATABASE_BACKEND", "postgresql"
    )

    mock_conn = MagicMock()

    mock_conn.execute.return_value.mappings.return_value.fetchone.return_value = {
        "number": 123
    }

    row = database.fetch_one(
        mock_conn,
        "SELECT 123 AS number",
    )

    assert row == {"number": 123}


def test_postgresql_fetch_all(monkeypatch):
    """Convert SQLAlchemy mapping rows into dictionaries."""

    monkeypatch.setattr(
        database, "DATABASE_BACKEND", "postgresql"
    )

    mock_conn = MagicMock()

    mock_conn.execute.return_value.mappings.return_value.fetchall.return_value = [
        {"number": 123},
        {"number": 456},
    ]

    rows = database.fetch_all(
        mock_conn,
        "SELECT number FROM example",
    )

    assert rows == [
        {"number": 123},
        {"number": 456},
    ]
