
"""Unit tests for RAG resource initialization.

Mock the SentenceTransformer constructor and ChromaDB client
so initialization can be tested without network access,
model downloads, or a running database.
"""

from unittest.mock import Mock

import pytest

import retrieve as rag


# --------------------------------------------------
# 1. Shared initialization fixtures
# --------------------------------------------------

@pytest.fixture
def resources(monkeypatch):
    """Provide isolated model and database dependencies."""

    # Reset global resources before each test.
    monkeypatch.setattr(rag, "model", None)
    monkeypatch.setattr(rag, "collection", None)

    # Simulate the pretrained embedding model.
    model = Mock()
    model_constructor = Mock(return_value=model)

    # Simulate the existing veterinary collection.
    collection = Mock()
    collection.count.return_value = 8233

    # Simulate the ChromaDB client.
    client = Mock()
    client.get_collection.return_value = collection

    http_client = Mock(return_value=client)

    # Replace external constructors.
    monkeypatch.setattr(
        rag,
        "SentenceTransformer",
        model_constructor,
    )

    monkeypatch.setattr(
        rag.chromadb,
        "HttpClient",
        http_client,
    )

    return {
        "model": model,
        "model_constructor": model_constructor,
        "collection": collection,
        "client": client,
        "http_client": http_client,
    }


# --------------------------------------------------
# 2. Successful initialization
# --------------------------------------------------

def test_initialize_loads_embedding_model(resources):
    """Load the expected pretrained sentence encoder."""
    rag.initialize()

    resources["model_constructor"].assert_called_once_with(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    assert rag.model is resources["model"]


def test_initialize_connects_to_chromadb(resources):
    """Connect using the configured ChromaDB host and port."""
    rag.initialize()

    resources["http_client"].assert_called_once_with(
        host=rag.CHROMA_HOST,
        port=rag.CHROMA_PORT,
    )


def test_initialize_uses_custom_connection_settings(
    monkeypatch,
    resources,
):
    """Forward custom host and port settings to ChromaDB."""
    monkeypatch.setattr(
        rag,
        "CHROMA_HOST",
        "test-chromadb",
    )

    monkeypatch.setattr(
        rag,
        "CHROMA_PORT",
        9000,
    )

    rag.initialize()

    resources["http_client"].assert_called_once_with(
        host="test-chromadb",
        port=9000,
    )


def test_initialize_loads_existing_collection(resources):
    """Retrieve the existing veterinary knowledge collection."""
    rag.initialize()

    resources["client"].get_collection.assert_called_once_with(
        name="veterinary_knowledge_semantic"
    )

    assert rag.collection is resources["collection"]

    # Initialization must not silently create an empty index.
    resources["client"].create_collection.assert_not_called()

    resources["client"].get_or_create_collection.assert_not_called()


def test_initialize_reports_collection_count(
    resources,
    capsys,
):
    """Report the loaded collection and its document count."""
    rag.initialize()

    resources["collection"].count.assert_called_once_with()

    output = capsys.readouterr().out

    assert "Connected to ChromaDB:" in output
    assert "veterinary_knowledge_semantic" in output
    assert "8233 chunks" in output


def test_initialize_empty_existing_collection(
    resources,
    capsys,
):
    """Document current behavior for an existing empty collection."""
    resources["collection"].count.return_value = 0

    rag.initialize()

    assert rag.collection is resources["collection"]

    output = capsys.readouterr().out

    assert "0 chunks" in output


# --------------------------------------------------
# 3. Initialization failure behavior
# --------------------------------------------------

def test_initialize_model_loading_failure(resources):
    """Stop initialization if the embedding model cannot load."""
    resources["model_constructor"].side_effect = RuntimeError(
        "Embedding model loading failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding model loading failed",
    ):
        rag.initialize()

    resources["http_client"].assert_not_called()

    assert rag.model is None
    assert rag.collection is None


def test_initialize_chromadb_connection_failure(resources):
    """Propagate a database connection failure."""
    resources["http_client"].side_effect = ConnectionError(
        "ChromaDB connection failed"
    )

    with pytest.raises(
        ConnectionError,
        match="ChromaDB connection failed",
    ):
        rag.initialize()

    resources["client"].get_collection.assert_not_called()

    assert rag.collection is None


def test_initialize_missing_collection(resources):
    """Fail when the required veterinary collection is missing."""
    resources["client"].get_collection.side_effect = RuntimeError(
        "Veterinary collection not found"
    )

    with pytest.raises(
        RuntimeError,
        match="Veterinary collection not found",
    ):
        rag.initialize()

    assert rag.collection is None

    # Do not hide a missing index by creating an empty one.
    resources["client"].create_collection.assert_not_called()

    resources["client"].get_or_create_collection.assert_not_called()


def test_initialize_collection_count_failure(resources):
    """Propagate a failure when checking the collection count."""
    resources["collection"].count.side_effect = RuntimeError(
        "Unable to read collection count"
    )

    with pytest.raises(
        RuntimeError,
        match="Unable to read collection count",
    ):
        rag.initialize()
