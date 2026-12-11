
import pytest
import requests
from fastapi.testclient import TestClient
import json
from unittest.mock import Mock
import main


@pytest.fixture
def client(monkeypatch):
    # Avoid requesting Cloud Run identity tokens.
    monkeypatch.setattr(main, "RAG_AUTH_ENABLED", False)

    with TestClient(main.app) as test_client:
        yield test_client
@pytest.fixture
def sample_passages():
    """Provide deterministic veterinary passages for RAG tests."""
    return [
        {
            "source": "veterinary_book.pdf",
            "page": 10,
            "text": "Dogs with diarrhea should be monitored for dehydration.",
        },
        {
            "source": "puppy_book.pdf",
            "page": 20,
            "text": "Puppies need regular exercise and socialization.",
        },
    ]


@pytest.fixture
def mock_retrieval(monkeypatch):
    """Replace the external RAG HTTP call with controlled responses."""

    def setup(results_per_call):
        responses = []

        # Prepare one HTTP response for each expected retrieval call.
        for passages in results_per_call:
            response = requests.Response()
            response.status_code = 200
            response._content = json.dumps(
                {"results": passages}
            ).encode("utf-8")

            responses.append(response)

        # Return responses sequentially to simulate retrieval and retry.
        mock_post = Mock(side_effect=responses)

        monkeypatch.setattr(main.requests, "post", mock_post)

        return mock_post

    return setup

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

def test_rag_no_passages(client, monkeypatch, mock_retrieval):
    """Return a fallback response when retrieval finds no passages."""

    mock_post = mock_retrieval([[]])

    # Neither evidence evaluation nor generation should be needed.
    evidence_mock = Mock()
    generation_mock = Mock()

    monkeypatch.setattr(main, "evaluate_evidence", evidence_mock)
    monkeypatch.setattr(main, "generate_answer", generation_mock)

    response = client.post(
        "/ask",
        json={"question": "What should I do if my dog has diarrhea?"},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["passages"] == []
    assert result["retrieval_evaluation"]["evidence_sufficient"] is False
    assert result["retrieval_evaluation"]["retry_performed"] is False
    assert "No relevant reference passages" in result["answer"]

    # Confirm that unnecessary LLM calls were avoided.
    assert mock_post.call_count == 1
    evidence_mock.assert_not_called()
    generation_mock.assert_not_called()

def test_rag_retry_success(
    client, monkeypatch, sample_passages, mock_retrieval
):
    """Retry retrieval with a larger top_k when evidence is insufficient."""

    mock_post = mock_retrieval([
        [sample_passages[0]],
        sample_passages,
    ])

    # First evaluation fails; the second evaluation succeeds.
    evidence_mock = Mock(
        side_effect=[
            {
                "evidence_sufficient": False,
                "relevance_scores": [1],
            },
            {
                "evidence_sufficient": True,
                "relevance_scores": [2, 0],
            },
        ]
    )

    generation_mock = Mock(
        return_value="Monitor your dog for dehydration."
    )

    monkeypatch.setattr(main, "evaluate_evidence", evidence_mock)
    monkeypatch.setattr(main, "generate_answer", generation_mock)

    monkeypatch.setattr(
        main,
        "evaluate_faithfulness",
        Mock(return_value={"faithful": True}),
    )

    question = "What should I monitor if my dog has diarrhea?"

    response = client.post(
        "/ask",
        json={"question": question, "top_k": 3},
    )

    assert response.status_code == 200

    result = response.json()
    evaluation = result["retrieval_evaluation"]

    assert evaluation["retry_performed"] is True
    assert evaluation["evidence_sufficient"] is True
    assert len(evaluation["evaluations"]) == 2

    # Verify that retrieval expanded from top_k=3 to top_k=8.
    assert mock_post.call_count == 2
    assert mock_post.call_args_list[0].kwargs["json"]["top_k"] == 3
    assert mock_post.call_args_list[1].kwargs["json"]["top_k"] == 8

    # Generation should happen only after sufficient evidence is found.
    generation_mock.assert_called_once_with(
        question, [sample_passages[0]]
    )

    assert result["answer"] == "Monitor your dog for dehydration."

def test_rag_retry_insufficient(
    client, monkeypatch, sample_passages, mock_retrieval
):
    """Do not generate an answer if evidence remains insufficient."""

    mock_post = mock_retrieval([
        sample_passages,
        sample_passages,
    ])

    evidence_mock = Mock(
        return_value={
            "evidence_sufficient": False,
            "relevance_scores": [0, 0],
        }
    )

    generation_mock = Mock()

    monkeypatch.setattr(main, "evaluate_evidence", evidence_mock)
    monkeypatch.setattr(main, "generate_answer", generation_mock)

    response = client.post(
        "/ask",
        json={"question": "What medication should I give my dog?"},
    )

    assert response.status_code == 200

    result = response.json()
    evaluation = result["retrieval_evaluation"]

    assert evaluation["retry_performed"] is True
    assert evaluation["evidence_sufficient"] is False
    assert len(evaluation["evaluations"]) == 2

    assert "veterinarian" in result["answer"].lower()

    # Stop after one retry and avoid unsupported generation.
    assert mock_post.call_count == 2
    assert evidence_mock.call_count == 2
    generation_mock.assert_not_called()

def test_rag_filters_irrelevant_passages(
    client, monkeypatch, sample_passages, mock_retrieval
):
    """Only relevant passages should be passed to answer generation."""

    mock_retrieval([sample_passages])

    monkeypatch.setattr(
        main,
        "evaluate_evidence",
        Mock(
            return_value={
                "evidence_sufficient": True,
                "relevance_scores": [2, 0],
            }
        ),
    )

    generation_mock = Mock(
        return_value="Monitor your dog for dehydration."
    )

    faithfulness_mock = Mock(
        return_value={"faithful": True}
    )

    monkeypatch.setattr(main, "generate_answer", generation_mock)
    monkeypatch.setattr(
        main, "evaluate_faithfulness", faithfulness_mock
    )

    question = "What should I monitor if my dog has diarrhea?"

    response = client.post(
        "/ask",
        json={"question": question},
    )

    assert response.status_code == 200

    # The passage with relevance score 0 must be excluded.
    expected_passages = [sample_passages[0]]

    generation_mock.assert_called_once_with(
        question, expected_passages
    )

    faithfulness_mock.assert_called_once_with(
        question,
        "Monitor your dog for dehydration.",
        expected_passages,
    )

    assert response.json()["passages"] == expected_passages

def test_rag_no_relevant_passages(
    client, monkeypatch, sample_passages, mock_retrieval
):
    """Handle inconsistent judgments with no relevant passages."""

    mock_retrieval([sample_passages])

    # Simulate a contradictory evaluator response.
    monkeypatch.setattr(
        main,
        "evaluate_evidence",
        Mock(
            return_value={
                "evidence_sufficient": True,
                "relevance_scores": [0, 0],
            }
        ),
    )

    generation_mock = Mock()

    monkeypatch.setattr(main, "generate_answer", generation_mock)

    response = client.post(
        "/ask",
        json={"question": "What should I monitor?"},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["passages"] == []
    assert "No sufficiently relevant" in result["answer"]

    # Do not generate an answer without relevant evidence.
    generation_mock.assert_not_called()

def test_rag_unfaithful_answer(
    client, monkeypatch, sample_passages, mock_retrieval
):
    """Replace unsupported generated answers with a safe fallback."""

    mock_retrieval([sample_passages])

    monkeypatch.setattr(
        main,
        "evaluate_evidence",
        Mock(
            return_value={
                "evidence_sufficient": True,
                "relevance_scores": [2, 0],
            }
        ),
    )

    unsupported_answer = "Unsupported medical recommendation."

    monkeypatch.setattr(
        main,
        "generate_answer",
        Mock(return_value=unsupported_answer),
    )

    monkeypatch.setattr(
        main,
        "evaluate_faithfulness",
        Mock(return_value={"faithful": False}),
    )

    response = client.post(
        "/ask",
        json={"question": "How should I treat my dog's diarrhea?"},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["faithfulness_evaluation"]["faithful"] is False

    # The original unsupported answer must not reach the user.
    assert unsupported_answer not in result["answer"]
    assert "veterinarian" in result["answer"].lower()
@pytest.mark.parametrize(
    "failing_function, expected_detail",
    [
        (
            "evaluate_evidence",
            "Evidence evaluation unavailable",
        ),
        (
            "generate_answer",
            "LLM generation unavailable",
        ),
        (
            "evaluate_faithfulness",
            "Faithfulness evaluation unavailable",
        ),
    ],
)
def test_rag_llm_service_failure(
    client,
    monkeypatch,
    sample_passages,
    mock_retrieval,
    failing_function,
    expected_detail,
):
    """Return HTTP 503 when an LLM-dependent stage fails."""

    mock_retrieval([sample_passages])

    # Configure normal responses for all three LLM stages.
    monkeypatch.setattr(
        main,
        "evaluate_evidence",
        Mock(
            return_value={
                "evidence_sufficient": True,
                "relevance_scores": [2, 0],
            }
        ),
    )

    monkeypatch.setattr(
        main,
        "generate_answer",
        Mock(return_value="Monitor your dog for dehydration."),
    )

    monkeypatch.setattr(
        main,
        "evaluate_faithfulness",
        Mock(return_value={"faithful": True}),
    )

    # Replace only the selected stage with a simulated failure.
    monkeypatch.setattr(
        main,
        failing_function,
        Mock(side_effect=RuntimeError("Simulated LLM outage")),
    )

    response = client.post(
        "/ask",
        json={"question": "What should I monitor?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == expected_detail