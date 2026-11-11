
import pytest
import requests
from fastapi.testclient import TestClient

import main


@pytest.fixture
def client(monkeypatch):
    # Avoid requesting Cloud Run identity tokens.
    monkeypatch.setattr(main, "RAG_AUTH_ENABLED", False)

    with TestClient(main.app) as test_client:
        yield test_client


def test_rag_success(client, monkeypatch):
    """Backend retrieves evidence and generates an answer."""

    passages = [
        {
            "source": "puppy_training.pdf",
            "page": 3,
            "text": "Take puppies outside regularly and reward them after toileting."
        }
    ]

    def mock_post(url, json, headers, timeout):
        assert url.endswith("/retrieve")
        assert json["top_k"] == 3
        assert headers == {}

        response = requests.Response()
        response.status_code = 200
        response._content = (
            __import__("json").dumps({"results": passages}).encode()
        )
        return response

    monkeypatch.setattr(main.requests, "post", mock_post)

    # Simulate the Gemini evidence evaluation.
    monkeypatch.setattr(
        main,
        "evaluate_evidence",
        lambda question, results: {
            "evidence_sufficient": True,
            "relevance_scores": [2],
        },
    )

    # Simulate Gemini answer generation.
    monkeypatch.setattr(
        main,
        "generate_answer",
        lambda question, results: "Take your puppy outside regularly.",
    )

    # Simulate Gemini faithfulness evaluation.
    monkeypatch.setattr(
        main,
        "evaluate_faithfulness",
        lambda question, answer, results: {
            "faithful": True,
        },
    )

    response = client.post(
        "/ask",
        json={
            "question": "How do I house-train a puppy?",
            "top_k": 3,
        },
    )

    assert response.status_code == 200

    result = response.json()
    assert result["answer"] == "Take your puppy outside regularly."
    assert result["retrieval_evaluation"]["evidence_sufficient"] is True
    assert result["faithfulness_evaluation"]["faithful"] is True
    assert len(result["passages"]) == 1


def test_rag_service_unavailable(client, monkeypatch):
    """A RAG network failure should return HTTP 503."""

    def mock_post(*args, **kwargs):
        raise requests.ConnectionError("Simulated RAG outage")

    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        "/ask",
        json={"question": "What should I feed my puppy?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "RAG service unavailable"


def test_rag_invalid_response(client, monkeypatch):
    """Backend rejects malformed retrieval results."""

    def mock_post(*args, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"results": {"invalid": "not a list"}}'
        return response

    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        "/ask",
        json={"question": "How much exercise does a puppy need?"},
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "Invalid RAG response"
