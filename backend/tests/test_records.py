
import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Keep all test records in a temporary SQLite database.
    test_db = tmp_path / "test_pawguide.db"

    monkeypatch.setattr(main, "DB_PATH", test_db)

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
