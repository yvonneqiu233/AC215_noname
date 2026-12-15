
import sqlite3

import pytest
from fastapi.testclient import TestClient

import database
import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Force SQLite for isolated testing.
    monkeypatch.setattr(
        database, "DATABASE_BACKEND", "sqlite"
    )

    # Keep all test records in a temporary SQLite database.
    test_db = tmp_path / "test_pawguide.db"

    monkeypatch.setattr(database, "DB_PATH", test_db)

    # Create tables in the temporary database.
    main.initialize_database()

    with TestClient(main.app) as test_client:
        yield test_client


def test_create_record(client):
    response = client.post(
        "/records",
        json={
            "puppy_id": "test-puppy",
            "observation_date": "2026-11-10",
            "age_weeks": 12,
            "weight_kg": 4.5,
            "appetite": "Normal",
            "activity": "Active",
            "stool_consistency": "Soft",
            "notes": "pytest test",
        },
    )

    assert response.status_code == 201

    result = response.json()
    assert result["status"] == "saved"
    assert result["record_id"] == 1
    assert result["puppy_id"] == "test-puppy"


def test_invalid_weight(client):
    response = client.post(
        "/records",
        json={
            "puppy_id": "test-puppy",
            "observation_date": "2026-11-10",
            "weight_kg": -2.0,
        },
    )

    assert response.status_code == 422


def test_get_health_history(client):
    # Create a record first.
    create_response = client.post(
        "/records",
        json={
            "puppy_id": "test-puppy",
            "observation_date": "2026-11-10",
            "age_weeks": 12,
            "weight_kg": 4.5,
        },
    )

    assert create_response.status_code == 201

    # Retrieve the same puppy's history.
    response = client.get("/records/test-puppy")

    assert response.status_code == 200

    result = response.json()
    assert result["puppy_id"] == "test-puppy"
    assert len(result["records"]) == 1
    assert result["records"][0]["weight_kg"] == 4.5
    assert result["records"][0]["age_weeks"] == 12

def test_create_record_with_optional_fields(client):
    """Save a record when optional health measurements are omitted."""

    response = client.post(
        "/records",
        json={
            "puppy_id": "test-puppy",
            "observation_date": "2026-11-10",
        },
    )

    assert response.status_code == 201

    # Retrieve the saved record to verify persisted default values.
    history = client.get("/records/test-puppy")

    assert history.status_code == 200

    record = history.json()["records"][0]

    # Unknown numerical measurements should remain null.
    assert record["age_weeks"] is None
    assert record["weight_kg"] is None

    # Verify the default values defined in the CheckIn schema.
    assert record["appetite"] == "Unknown"
    assert record["activity"] == "Unknown"
    assert record["stool_consistency"] == "Unknown"
    assert record["notes"] == ""


@pytest.mark.parametrize(
    "invalid_fields",
    [
        {"puppy_id": ""},
        {"observation_date": "not-a-date"},
        {"observation_date": "2026-02-30"},
        {"age_weeks": 0},
        {"age_weeks": -1},
        {"weight_kg": 0},
        {"weight_kg": "invalid-weight"},
    ],
    ids=[
        "empty-puppy-id",
        "invalid-date-format",
        "nonexistent-date",
        "zero-age",
        "negative-age",
        "zero-weight",
        "invalid-weight-type",
    ],
)
def test_invalid_record_fields(client, invalid_fields):
    """Reject invalid observations before writing to the database."""

    payload = {
        "puppy_id": "test-puppy",
        "observation_date": "2026-11-10",
        "age_weeks": 12,
        "weight_kg": 4.5,
    }

    # Override one valid field with an invalid test value.
    payload.update(invalid_fields)

    response = client.post("/records", json=payload)

    assert response.status_code == 422

    # Confirm that validation failures did not create database rows.
    with main.db_connection() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM checkins"
        ).fetchone()[0]

    assert count == 0


@pytest.mark.parametrize(
    "missing_field",
    ["puppy_id", "observation_date"],
)
def test_missing_required_field(client, missing_field):
    """Reject requests missing required observation fields."""

    payload = {
        "puppy_id": "test-puppy",
        "observation_date": "2026-11-10",
    }

    # Remove one required field from an otherwise valid request.
    payload.pop(missing_field)

    response = client.post("/records", json=payload)

    assert response.status_code == 422


def test_empty_health_history(client):
    """Return an empty history for a puppy with no saved records."""

    response = client.get("/records/unknown-puppy")

    assert response.status_code == 200

    assert response.json() == {
        "puppy_id": "unknown-puppy",
        "records": [],
    }


def test_records_isolated_by_puppy(client):
    """Return only the observations belonging to the requested puppy."""

    # Create observations for two different puppies.
    for puppy_id, weight in [
        ("puppy-a", 4.5),
        ("puppy-b", 8.0),
    ]:
        response = client.post(
            "/records",
            json={
                "puppy_id": puppy_id,
                "observation_date": "2026-11-10",
                "weight_kg": weight,
            },
        )

        assert response.status_code == 201

    history_a = client.get("/records/puppy-a")
    history_b = client.get("/records/puppy-b")

    assert history_a.status_code == 200
    assert history_b.status_code == 200

    records_a = history_a.json()["records"]
    records_b = history_b.json()["records"]

    # Verify that records are filtered by puppy ID.
    assert len(records_a) == 1
    assert len(records_b) == 1

    assert records_a[0]["puppy_id"] == "puppy-a"
    assert records_a[0]["weight_kg"] == 4.5

    assert records_b[0]["puppy_id"] == "puppy-b"
    assert records_b[0]["weight_kg"] == 8.0


def test_health_history_sorted_by_date(client):
    """Return longitudinal observations in newest-first order."""

    # Insert observations in a deliberately unsorted order.
    observations = [
        ("2026-11-10", 4.5),
        ("2026-11-12", 4.8),
        ("2026-11-11", 4.6),
    ]

    for observation_date, weight in observations:
        response = client.post(
            "/records",
            json={
                "puppy_id": "test-puppy",
                "observation_date": observation_date,
                "weight_kg": weight,
            },
        )

        assert response.status_code == 201

    response = client.get("/records/test-puppy")

    assert response.status_code == 200

    records = response.json()["records"]

    # Verify chronological sorting rather than insertion order.
    assert [
        record["observation_date"] for record in records
    ] == [
        "2026-11-12",
        "2026-11-11",
        "2026-11-10",
    ]

    assert [
        record["weight_kg"] for record in records
    ] == [4.8, 4.6, 4.5]


def test_same_date_records_sorted_by_id(client):
    """Return the most recently inserted record first for tied dates."""

    record_ids = []

    # Create two observations with the same observation date.
    for weight in [4.5, 4.7]:
        response = client.post(
            "/records",
            json={
                "puppy_id": "test-puppy",
                "observation_date": "2026-11-10",
                "weight_kg": weight,
            },
        )

        assert response.status_code == 201
        record_ids.append(response.json()["record_id"])

    response = client.get("/records/test-puppy")

    assert response.status_code == 200

    records = response.json()["records"]

    # Verify the secondary SQL sorting criterion: ID descending.
    assert [record["id"] for record in records] == (
        record_ids[::-1]
    )


def test_record_without_image(client):
    """Preserve health observations that have no attached photograph."""

    response = client.post(
        "/records",
        json={
            "puppy_id": "test-puppy",
            "observation_date": "2026-11-10",
        },
    )

    assert response.status_code == 201

    history = client.get("/records/test-puppy")

    assert history.status_code == 200

    records = history.json()["records"]

    # A LEFT JOIN should retain records without image analysis.
    assert len(records) == 1

    record = records[0]

    assert record["has_image"] == 0
    assert record["analysis_status"] is None
    assert record["predicted_label"] is None
    assert record["class_probabilities"] is None
    assert record["model_version"] is None


def test_database_transaction_rollback(client):
    """Roll back uncommitted changes when a database operation fails."""

    with pytest.raises(
        RuntimeError,
        match="Simulated transaction failure",
    ), main.db_connection() as conn:

        # Insert a row inside an uncommitted transaction.
        conn.execute(
            """
                INSERT INTO checkins (
                    puppy_id,
                    observation_date
                )
                VALUES (?, ?)
                """,
            ("rollback-puppy", "2026-11-10"),
        )

        # Simulate a failure before the transaction is committed.
        raise RuntimeError("Simulated transaction failure")

    # Open a new connection and verify that the row was rolled back.
    with main.db_connection() as conn:
        count = conn.execute(
            """
            SELECT COUNT(*)
            FROM checkins
            WHERE puppy_id = ?
            """,
            ("rollback-puppy",),
        ).fetchone()[0]

    assert count == 0


def test_delete_removes_only_selected_record_and_photo(client, monkeypatch, tmp_path):
    import storage

    monkeypatch.setattr(storage, "IMAGE_DIR", tmp_path / "images")
    payload = {"puppy_id": "mochi", "observation_date": "2026-12-02"}
    first, second = [client.post("/records", json=payload).json()["record_id"] for _ in range(2)]
    with database.db_connection() as conn:
        conn.execute("INSERT INTO checkin_images (record_id, image_filename, analysis_status) VALUES (?, ?, ?)",
                     (first, "sample.png", "not_analyzed"))
    storage.save_image("sample.png", b"sample")
    url = f"/puppies/mochi/records/{first}"
    assert client.delete(f"/puppies/other/records/{first}").status_code == 404
    # Make SQLite reject the transaction at commit, after the DELETE statements.
    with database.db_connection() as conn:
        conn.execute("CREATE TABLE commit_guard (record_id INTEGER REFERENCES checkins(id) DEFERRABLE INITIALLY DEFERRED)")
        conn.execute("INSERT INTO commit_guard VALUES (?)", (first,))
    with pytest.raises(sqlite3.IntegrityError):
        client.delete(url)
    assert client.get(f"/records/{first}/image").content == b"sample"
    with database.db_connection() as conn:
        assert conn.execute("SELECT count(*) FROM pending_image_deletions").fetchone()[0] == 0
        conn.execute("DELETE FROM commit_guard")

    with monkeypatch.context() as m:
        def unavailable(filename):
            raise OSError("storage unavailable")
        m.setattr(main, "delete_image", unavailable)
        assert client.delete(url).status_code == 204
    assert client.get(f"/records/{first}/image").status_code == 404
    assert (storage.IMAGE_DIR / "sample.png").exists()
    with database.db_connection() as conn:
        assert conn.execute("SELECT image_filename FROM pending_image_deletions").fetchone()[0] == "sample.png"
    main.retry_photo_deletions()
    with database.db_connection() as conn:
        assert conn.execute("SELECT count(*) FROM pending_image_deletions").fetchone()[0] == 0
    assert client.delete(url).status_code == 404
    assert not (storage.IMAGE_DIR / "sample.png").exists()
    assert [r["id"] for r in client.get("/records/mochi").json()["records"]] == [second]
    assert client.delete(f"/puppies/mochi/records/{second}").status_code == 204


def test_shared_demo_protects_records_images_and_avatar(client):
    payload = {"puppy_id": "puppy_001", "observation_date": "2026-12-08"}
    with database.db_connection() as conn:
        row = database.fetch_one(conn, """
            INSERT INTO checkins (puppy_id, observation_date)
            VALUES (:puppy_id, :observation_date) RETURNING id
        """, payload)
    record_id = row["id"]
    assert client.post("/records", json=payload).status_code == 403
    assert client.delete(f"/puppies/puppy_001/records/{record_id}").status_code == 403
    photo = {"file": ("sample.jpg", b"sample", "image/jpeg")}
    assert client.post(f"/records/{record_id}/image", files=photo).status_code == 403
    assert client.put("/puppies/puppy_001/avatar", files=photo).status_code == 403
    assert [r["id"] for r in client.get("/records/puppy_001").json()["records"]] == [record_id]
    context = main.load_health_context("puppy_001")
    assert context["window_end"] == "2026-12-08"
    assert context["records"][0]["id"] == record_id
