
"""Unit tests for the RAG retrieval pipeline.

Test the actual retrieval logic while mocking the embedding
model and ChromaDB collection to avoid external dependencies.
"""

import json
from unittest.mock import Mock

import pytest

import retrieve as rag


# --------------------------------------------------
# 1. Shared test fixtures
# --------------------------------------------------

@pytest.fixture
def mock_model(monkeypatch):
    """Provide a deterministic query embedding."""
    model = Mock()

    model.encode.return_value.tolist.return_value = [
        [0.1, 0.2, 0.3]
    ]

    monkeypatch.setattr(rag, "model", model)

    return model


@pytest.fixture
def sample_results():
    """Simulate the nested response returned by ChromaDB."""
    return {
        "ids": [
            ["chunk-001", "chunk-002"]
        ],
        "documents": [
            [
                "Dogs with diarrhea should be monitored for dehydration.",
                "Puppies may experience digestive problems.",
            ]
        ],
        "metadatas": [
            [
                {
                    "source": "veterinary_book.pdf",
                    "page": 10,
                },
                {
                    "source": "puppy_book.pdf",
                    "page": 20,
                },
            ]
        ],
        "distances": [
            [0.123456, 0.234567]
        ],
    }


@pytest.fixture
def mock_collection(monkeypatch, sample_results):
    """Replace ChromaDB with a predictable collection."""
    collection = Mock()

    collection.name = rag.COLLECTION_NAME
    collection.query.return_value = sample_results

    monkeypatch.setattr(rag, "collection", collection)

    return collection


# --------------------------------------------------
# 2. Embedding generation
# --------------------------------------------------

def test_query_embedding_generation(mock_model, mock_collection):
    """Encode the query using normalized embeddings."""
    question = "What causes diarrhea in puppies?"

    rag.retrieve(question)

    mock_model.encode.assert_called_once_with(
        [question],
        normalize_embeddings=True,
    )


def test_embedding_forwarded_to_chromadb(
    mock_model,
    mock_collection,
):
    """Pass the generated embedding to the vector database."""
    rag.retrieve("Puppy health", top_k=2)

    mock_collection.query.assert_called_once_with(
        query_embeddings=[[0.1, 0.2, 0.3]],
        n_results=2,
        include=["documents", "metadatas", "distances"],
    )


# --------------------------------------------------
# 3. Retrieval parameters
# --------------------------------------------------

def test_default_top_k(mock_model, mock_collection):
    """Use three passages when top_k is not specified."""
    rag.retrieve("Puppy health")

    kwargs = mock_collection.query.call_args.kwargs

    assert kwargs["n_results"] == 3


@pytest.mark.parametrize("top_k", [1, 5, 8, 20])
def test_custom_top_k(
    mock_model,
    mock_collection,
    top_k,
):
    """Forward the requested number of passages to ChromaDB."""
    rag.retrieve("Puppy health", top_k=top_k)

    kwargs = mock_collection.query.call_args.kwargs

    assert kwargs["n_results"] == top_k


# --------------------------------------------------
# 4. Retrieval result formatting
# --------------------------------------------------

def test_retrieval_result_format(mock_model, mock_collection):
    """Convert the ChromaDB response into the API passage format."""
    passages = rag.retrieve("Puppy diarrhea", top_k=2)

    assert passages == [
        {
            "chunk_id": "chunk-001",
            "source": "veterinary_book.pdf",
            "page": 10,
            "text": (
                "Dogs with diarrhea should be "
                "monitored for dehydration."
            ),
            "distance": 0.123456,
        },
        {
            "chunk_id": "chunk-002",
            "source": "puppy_book.pdf",
            "page": 20,
            "text": "Puppies may experience digestive problems.",
            "distance": 0.234567,
        },
    ]


def test_retrieval_preserves_result_order(
    mock_model,
    mock_collection,
):
    """Preserve the ranking returned by ChromaDB."""
    passages = rag.retrieve("Puppy diarrhea")

    assert [p["chunk_id"] for p in passages] == [
        "chunk-001",
        "chunk-002",
    ]


def test_empty_retrieval_results(mock_model, mock_collection):
    """Return an empty list when ChromaDB finds no passages."""
    mock_collection.query.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }

    passages = rag.retrieve("Unknown topic")

    assert passages == []


def test_fewer_results_than_top_k(mock_model, mock_collection):
    """Allow ChromaDB to return fewer passages than requested."""
    passages = rag.retrieve("Puppy health", top_k=8)

    assert len(passages) == 2


def test_single_retrieval_result(mock_model, mock_collection):
    """Handle a collection response containing one passage."""
    mock_collection.query.return_value = {
        "ids": [["chunk-001"]],
        "documents": [["Monitor the puppy's hydration."]],
        "metadatas": [
            [{"source": "puppy_book.pdf", "page": 5}]
        ],
        "distances": [[0.12]],
    }

    passages = rag.retrieve("Puppy health", top_k=1)

    assert len(passages) == 1
    assert passages[0]["chunk_id"] == "chunk-001"
    assert passages[0]["source"] == "puppy_book.pdf"
    assert passages[0]["page"] == 5
    assert passages[0]["distance"] == 0.12


# --------------------------------------------------
# 5. Resource initialization behavior
# --------------------------------------------------

def test_initialized_resources_are_reused(
    monkeypatch,
    mock_model,
    mock_collection,
):
    """Do not reload the model or collection for every request."""
    initialize = Mock()

    monkeypatch.setattr(rag, "initialize", initialize)

    rag.retrieve("First question")
    rag.retrieve("Second question")

    initialize.assert_not_called()

    assert mock_model.encode.call_count == 2
    assert mock_collection.query.call_count == 2


@pytest.mark.parametrize(
    "missing_resource",
    ["model", "collection", "both"],
)
def test_lazy_initialization(
    monkeypatch,
    mock_model,
    mock_collection,
    missing_resource,
):
    """Initialize missing resources before performing retrieval."""

    if missing_resource in ("model", "both"):
        monkeypatch.setattr(rag, "model", None)

    if missing_resource in ("collection", "both"):
        monkeypatch.setattr(rag, "collection", None)

    def restore_resources():
        rag.model = mock_model
        rag.collection = mock_collection

    initialize = Mock(side_effect=restore_resources)

    monkeypatch.setattr(rag, "initialize", initialize)

    passages = rag.retrieve("Puppy health")

    initialize.assert_called_once_with()

    assert len(passages) == 2


# --------------------------------------------------
# 6. Failure behavior
# --------------------------------------------------

def test_embedding_failure(mock_model, mock_collection):
    """Propagate an embedding failure without querying ChromaDB."""
    mock_model.encode.side_effect = RuntimeError(
        "Embedding model unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding model unavailable",
    ):
        rag.retrieve("Puppy health")

    mock_collection.query.assert_not_called()


def test_chromadb_query_failure(mock_model, mock_collection):
    """Propagate a ChromaDB query failure to the API layer."""
    mock_collection.query.side_effect = RuntimeError(
        "ChromaDB unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="ChromaDB unavailable",
    ):
        rag.retrieve("Puppy health")


# --------------------------------------------------
# 7. Structured retrieval logging
# --------------------------------------------------

def test_structured_retrieval_log(
    monkeypatch,
    mock_model,
    mock_collection,
):
    """Verify the structured log emitted for successful retrieval."""
    log_info = Mock()

    monkeypatch.setattr(rag.logger, "info", log_info)

    rag.retrieve("Puppy health", top_k=2)

    log_info.assert_called_once()

    event = json.loads(log_info.call_args.args[0])

    assert event["event"] == "rag_retrieval"
    assert event["status"] == "success"
    assert event["collection"] == rag.COLLECTION_NAME
    assert event["top_k"] == 2
    assert event["num_results"] == 2
    assert event["distances"] == [0.1235, 0.2346]

    assert isinstance(event["retrieval_ms"], (int, float))
    assert event["retrieval_ms"] >= 0


def test_retrieval_latency_calculation(
    monkeypatch,
    mock_model,
    mock_collection,
):
    """Verify that query duration is converted to milliseconds."""
    timer = Mock(side_effect=[10.0, 10.125])
    log_info = Mock()

    monkeypatch.setattr(rag.time, "perf_counter", timer)
    monkeypatch.setattr(rag.logger, "info", log_info)

    rag.retrieve("Puppy health")

    event = json.loads(log_info.call_args.args[0])

    assert event["retrieval_ms"] == 125.0


def test_empty_retrieval_logging(
    monkeypatch,
    mock_model,
    mock_collection,
):
    """Log zero results and an empty distance list."""
    mock_collection.query.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }

    log_info = Mock()

    monkeypatch.setattr(rag.logger, "info", log_info)

    rag.retrieve("Unknown topic")

    event = json.loads(log_info.call_args.args[0])

    assert event["num_results"] == 0
    assert event["distances"] == []
    assert event["status"] == "success"


def test_retrieval_log_excludes_raw_content(
    monkeypatch,
    mock_model,
    mock_collection,
):
    """Avoid including raw user queries or passages in retrieval logs."""
    log_info = Mock()

    monkeypatch.setattr(rag.logger, "info", log_info)

    question = "My puppy has a private health concern."

    rag.retrieve(question)

    raw_log = log_info.call_args.args[0]
    event = json.loads(raw_log)

    assert question not in raw_log

    assert "query" not in event
    assert "documents" not in event
    assert "text" not in event
    assert "passages" not in event
