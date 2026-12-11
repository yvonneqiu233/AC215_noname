
"""Unit tests for retrieval relevance and evidence sufficiency checks."""

import json
from unittest.mock import Mock

import pytest

import retrieval_guard


@pytest.fixture
def sample_passages():
    """Provide deterministic passages without querying ChromaDB."""
    return [
        {"text": "Monitor dogs with diarrhea for dehydration."},
        {"text": "Puppies benefit from regular exercise."},
    ]


@pytest.fixture
def mock_gemini(monkeypatch):
    """Mock the Gemini SDK while executing the real retrieval guard."""

    # Provide a test-only project ID without using cloud credentials.
    monkeypatch.setenv("GCP_PROJECT", "test-project")
    monkeypatch.setenv("GCP_LOCATION", "global")

    mock_client = Mock()
    mock_constructor = Mock(return_value=mock_client)

    # Prevent the creation of a real Vertex AI client.
    monkeypatch.setattr(
        retrieval_guard.genai,
        "Client",
        mock_constructor,
    )

    return mock_client, mock_constructor


def test_empty_passages(mock_gemini):
    """Return insufficient evidence without calling Gemini."""

    _, mock_constructor = mock_gemini

    result = retrieval_guard.evaluate_evidence(
        "What should I monitor?",
        [],
    )

    assert result == {
        "relevance_scores": [],
        "evidence_sufficient": False,
        "reason": "No passages retrieved.",
    }

    # Empty retrieval results should not trigger an LLM request.
    mock_constructor.assert_not_called()


@pytest.mark.parametrize("sufficient", [True, False])
def test_valid_evidence_judgment(
    mock_gemini, sample_passages, sufficient
):
    """Parse valid Gemini judgments for both sufficiency outcomes."""

    mock_client, mock_constructor = mock_gemini

    expected = {
        "relevance_scores": [2, 0],
        "evidence_sufficient": sufficient,
        "reason": "Test evidence judgment.",
    }

    # Simulate the JSON response returned by Gemini.
    mock_client.models.generate_content.return_value.text = (
        json.dumps(expected)
    )

    question = "What should I monitor if my dog has diarrhea?"

    result = retrieval_guard.evaluate_evidence(
        question,
        sample_passages,
    )

    assert result == expected

    # Verify the Vertex AI client configuration.
    mock_constructor.assert_called_once_with(
        vertexai=True,
        project="test-project",
        location="global",
    )

    # Verify that the real function constructs the expected request.
    generate_mock = mock_client.models.generate_content
    generate_mock.assert_called_once()

    request = generate_mock.call_args.kwargs

    assert request["model"] == retrieval_guard.MODEL_NAME
    assert question in request["contents"]

    # Both retrieved passages must appear in the evaluation prompt.
    for passage in sample_passages:
        assert passage["text"] in request["contents"]

    assert "Return exactly 2 relevance scores" in request["contents"]

    # Check deterministic generation and structured JSON output.
    assert request["config"].temperature == 0
    assert request["config"].response_mime_type == "application/json"
    assert (
        request["config"].system_instruction
        == retrieval_guard.SYSTEM_INSTRUCTION
    )


@pytest.mark.parametrize("response_text", ["", None])
def test_empty_gemini_response(
    mock_gemini, sample_passages, response_text
):
    """Reject missing or empty Gemini judgments."""

    mock_client, _ = mock_gemini

    mock_client.models.generate_content.return_value.text = (
        response_text
    )
    # when error, need it to raise ValueError to pass
    with pytest.raises(
        ValueError,
        match="Gemini returned an empty judgment",
    ):
        retrieval_guard.evaluate_evidence(
            "What should I monitor?",
            sample_passages,
        )


def test_invalid_json_response(mock_gemini, sample_passages):
    """Reject Gemini responses that are not valid JSON."""

    mock_client, _ = mock_gemini

    mock_client.models.generate_content.return_value.text = (
        "This is not valid JSON."
    )

    with pytest.raises(json.JSONDecodeError):
        retrieval_guard.evaluate_evidence(
            "What should I monitor?",
            sample_passages,
        )


@pytest.mark.parametrize(
    "invalid_scores",
    [
        "2,0",       # Scores must be a list.
        [2],         # One score is required per passage.
        [2, 0, 1],   # Extra scores are not allowed.
        [3, 0],      # Scores must be between 0 and 2.
        [-1, 0],     # Negative scores are invalid.
        [1.5, 0],    # Scores must be integers.
        [True, 0],   # Boolean values are not valid scores.
    ],
)
def test_invalid_relevance_scores(
    mock_gemini, sample_passages, invalid_scores
):
    """Reject malformed or out-of-range relevance scores."""

    mock_client, _ = mock_gemini

    judgment = {
        "relevance_scores": invalid_scores,
        "evidence_sufficient": True,
        "reason": "Test judgment.",
    }

    mock_client.models.generate_content.return_value.text = (
        json.dumps(judgment)
    )

    with pytest.raises(
        ValueError,
        match="Invalid relevance scores",
    ):
        retrieval_guard.evaluate_evidence(
            "What should I monitor?",
            sample_passages,
        )


@pytest.mark.parametrize("invalid_sufficiency", ["true", 1, None])
def test_invalid_evidence_sufficiency(
    mock_gemini, sample_passages, invalid_sufficiency
):
    """Require a real boolean for the sufficiency judgment."""

    mock_client, _ = mock_gemini

    judgment = {
        "relevance_scores": [2, 0],
        "evidence_sufficient": invalid_sufficiency,
        "reason": "Test judgment.",
    }

    mock_client.models.generate_content.return_value.text = (
        json.dumps(judgment)
    )

    with pytest.raises(
        ValueError,
        match="Invalid evidence sufficiency result",
    ):
        retrieval_guard.evaluate_evidence(
            "What should I monitor?",
            sample_passages,
        )


@pytest.mark.parametrize("invalid_reason", [None, 123, ["reason"]])
def test_invalid_judgment_reason(
    mock_gemini, sample_passages, invalid_reason
):
    """Require the explanation to be a string."""

    mock_client, _ = mock_gemini

    judgment = {
        "relevance_scores": [2, 0],
        "evidence_sufficient": True,
        "reason": invalid_reason,
    }

    mock_client.models.generate_content.return_value.text = (
        json.dumps(judgment)
    )

    with pytest.raises(
        ValueError,
        match="Invalid judgment reason",
    ):
        retrieval_guard.evaluate_evidence(
            "What should I monitor?",
            sample_passages,
        )


def test_gemini_service_failure(mock_gemini, sample_passages):
    """Propagate SDK failures to the backend error handler."""

    mock_client, _ = mock_gemini

    # Simulate a failure from the external Gemini service.
    mock_client.models.generate_content.side_effect = (
        RuntimeError("Simulated Gemini outage")
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated Gemini outage",
    ):
        retrieval_guard.evaluate_evidence(
            "What should I monitor?",
            sample_passages,
        )
