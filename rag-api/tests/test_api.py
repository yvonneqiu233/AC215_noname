
"""Test the HTTP contract of the PawGuide RAG API.

Mock retrieval dependencies so API tests do not require
a running ChromaDB server or downloaded model weights.
"""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture
def sample_passages():
    """Provide deterministic retrieval results for API tests."""
    return [
        {
            "chunk_id": "book-p10-s0",
            "source": "veterinary_book.pdf",
            "page": 10,
            "text": "Dogs with diarrhea should be monitored for dehydration.",
            "distance": 0.15,
        },
        {
            "chunk_id": "book-p20-s0",
            "source": "veterinary_book.pdf",
            "page": 20,
            "text": "Puppies may experience digestive problems.",
            "distance": 0.25,
        },
    ]


@pytest.fixture
def mock_initialize(monkeypatch):
    """Prevent startup from loading the model or connecting to ChromaDB."""
    mocked = Mock()
    monkeypatch.setattr(main, "initialize", mocked)
    return mocked


@pytest.fixture
def mock_retrieve(monkeypatch, sample_passages):
    """Replace the real retrieval function with predictable results."""
    mocked = Mock(return_value=sample_passages)
    monkeypatch.setattr(main, "retrieve", mocked)
    return mocked


@pytest.fixture
def client(mock_initialize, mock_retrieve):
    """Run the FastAPI application with mocked external dependencies."""
    with TestClient(main.app) as test_client:
        yield test_client


# --------------------------------------------------
# 1. Startup and health endpoint
# --------------------------------------------------

def test_health_endpoint(client, mock_retrieve):
    """The health endpoint should return HTTP 200 without retrieval."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

    mock_retrieve.assert_not_called()


def test_initialize_called_once(client, mock_initialize):
    """Shared retrieval resources should initialize once per lifespan."""
    client.get("/health")
    client.get("/health")

    mock_initialize.assert_called_once_with()


# --------------------------------------------------
# 2. Successful retrieval and API response contract
# --------------------------------------------------

def test_retrieve_success(client, mock_retrieve, sample_passages):
    """Return the original query and retrieved passages."""
    question = "What causes diarrhea in puppies?"

    response = client.post(
        "/retrieve",
        json={"query": question, "top_k": 2},
    )

    assert response.status_code == 200

    assert response.json() == {
        "query": question,
        "results": sample_passages,
    }

    mock_retrieve.assert_called_once_with(
        query=question,
        top_k=2,
    )


def test_retrieve_default_top_k(client, mock_retrieve):
    """Use top_k=3 when the caller does not provide a value."""
    question = "What are signs of dehydration?"

    response = client.post(
        "/retrieve",
        json={"query": question},
    )

    assert response.status_code == 200

    mock_retrieve.assert_called_once_with(
        query=question,
        top_k=3,
    )


@pytest.mark.parametrize("top_k", [1, 20])
def test_retrieve_top_k_boundaries(client, mock_retrieve, top_k):
    """Accept both valid boundaries of the top_k range."""
    response = client.post(
        "/retrieve",
        json={"query": "Puppy health", "top_k": top_k},
    )

    assert response.status_code == 200

    mock_retrieve.assert_called_once_with(
        query="Puppy health",
        top_k=top_k,
    )


def test_retrieve_empty_results(client, mock_retrieve):
    """Return an empty result list when no passages are retrieved."""
    mock_retrieve.return_value = []

    response = client.post(
        "/retrieve",
        json={"query": "Unknown veterinary topic"},
    )

    assert response.status_code == 200

    assert response.json() == {
        "query": "Unknown veterinary topic",
        "results": [],
    }


# --------------------------------------------------
# 3. Request validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "payload",
    [
        {},                                      # Missing query
        {"query": ""},                           # Empty query
        {"query": None},                         # Null query
        {"query": 123},                          # Invalid query type
        {"query": "Puppy health", "top_k": 0},     # Below minimum
        {"query": "Puppy health", "top_k": -1},    # Negative value
        {"query": "Puppy health", "top_k": 21},    # Above maximum
        {"query": "Puppy health", "top_k": 1.5},   # Noninteger value
        {"query": "Puppy health", "top_k": "abc"}, # Invalid value
        {"query": "Puppy health", "top_k": None},  # Null top_k
    ],
)
def test_retrieve_invalid_request(client, mock_retrieve, payload):
    """Reject invalid input before calling the retrieval function."""
    response = client.post("/retrieve", json=payload)

    assert response.status_code == 422

    mock_retrieve.assert_not_called()


# --------------------------------------------------
# 4. Service failure behavior
# --------------------------------------------------

def test_retrieve_internal_error(mock_initialize, mock_retrieve):
    """Return HTTP 500 when an unhandled retrieval exception occurs."""
    mock_retrieve.side_effect = RuntimeError(
        "Simulated ChromaDB connection failure"
    )

    with TestClient(
        main.app,
        raise_server_exceptions=False,
    ) as test_client:

        response = test_client.post(
            "/retrieve",
            json={"query": "Puppy health"},
        )

    assert response.status_code == 500


def test_startup_initialization_failure(mock_initialize):
    """Prevent normal startup if required retrieval resources are missing."""
    mock_initialize.side_effect = RuntimeError(
        "Simulated missing ChromaDB collection"
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated missing ChromaDB collection",
    ):
        with TestClient(main.app):
            pass
