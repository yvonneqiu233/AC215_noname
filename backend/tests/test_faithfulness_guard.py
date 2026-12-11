
"""Unit tests for answer faithfulness and citation evaluation."""

import json
from unittest.mock import Mock

import pytest

import faithfulness_guard


@pytest.fixture
def sample_passages():
    """Provide deterministic evidence with source and page metadata."""
    return [
        {
            "source": "veterinary_book.pdf",
            "page": 10,
            "text": "Dogs with diarrhea should be monitored for dehydration.",
        },
        {
            "source": "puppy_book.pdf",
            "page": 20,
            "text": "Puppies benefit from regular exercise.",
        },
    ]


@pytest.fixture
def mock_gemini(monkeypatch):
    """Mock the external Gemini SDK without using cloud credentials."""

    # Set deterministic environment variables for the test.
    monkeypatch.setenv("GCP_PROJECT", "test-project")
    monkeypatch.setenv("GCP_LOCATION", "global")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    mock_client = Mock()
    mock_constructor = Mock(return_value=mock_client)

    # Execute the real guard function but replace the external SDK.
    monkeypatch.setattr(
        faithfulness_guard.genai,
        "Client",
        mock_constructor,
    )

    return mock_client, mock_constructor


@pytest.mark.parametrize(
    "judgment",
    [
        {
            "faithful": True,
            "unsupported_claims": [],
            "reason": "All factual claims are supported.",
        },
        {
            "faithful": False,
            "unsupported_claims": [
                "The cited passage does not support the claim."
            ],
            "reason": "Incorrect citation.",
        },
    ],
    ids=["faithful", "unfaithful"],
)
def test_valid_faithfulness_judgment(
    mock_gemini, sample_passages, judgment
):
    """Parse valid judgments and verify the generated Gemini request."""

    mock_client, mock_constructor = mock_gemini

    # Simulate a structured response from the external evaluator.
    mock_client.models.generate_content.return_value.text = (
        json.dumps(judgment)
    )

    question = "What should I monitor if my dog has diarrhea?"
    answer = "Monitor your dog for dehydration [1]."

    result = faithfulness_guard.evaluate_faithfulness(
        question,
        answer,
        sample_passages,
    )

    assert result == judgment

    # Verify the Vertex AI client configuration.
    mock_constructor.assert_called_once_with(
        vertexai=True,
        project="test-project",
        location="global",
    )

    generate_mock = mock_client.models.generate_content
    generate_mock.assert_called_once()

    request = generate_mock.call_args.kwargs

    assert request["model"] == "gemini-2.5-flash"

    # Verify that the question and generated answer enter the prompt.
    prompt = request["contents"]

    assert question in prompt
    assert answer in prompt

    # Verify that passage numbering and citation metadata are preserved.
    for i, passage in enumerate(sample_passages, start=1):
        expected_evidence = (
            f"[{i}] Source: {passage['source']}, "
            f"page: {passage['page']}\n"
            f"{passage['text']}"
        )

        assert expected_evidence in prompt

    # Ensure that the prompt includes citation validation instructions.
    assert (
        "Check that citation numbers refer to existing passages."
        in prompt
    )

    # Verify structured output and deterministic generation settings.
    assert request["config"].temperature == 0
    assert request["config"].response_mime_type == "application/json"


@pytest.mark.parametrize(
    "response_text",
    ["", "This is not valid JSON."],
    ids=["empty-response", "malformed-json"],
)
def test_invalid_json_response(
    mock_gemini, sample_passages, response_text
):
    """Reject responses that cannot be parsed as JSON."""

    mock_client, _ = mock_gemini

    mock_client.models.generate_content.return_value.text = (
        response_text
    )

    with pytest.raises(json.JSONDecodeError):
        faithfulness_guard.evaluate_faithfulness(
            "What should I monitor?",
            "Monitor for dehydration.",
            sample_passages,
        )


def test_missing_response_text(mock_gemini, sample_passages):
    """Reject a Gemini response with no text content."""

    mock_client, _ = mock_gemini

    mock_client.models.generate_content.return_value.text = None

    with pytest.raises(TypeError):
        faithfulness_guard.evaluate_faithfulness(
            "What should I monitor?",
            "Monitor for dehydration.",
            sample_passages,
        )


@pytest.mark.parametrize(
    "invalid_faithful",
    ["true", 1, None],
)
def test_invalid_faithfulness_value(
    mock_gemini, sample_passages, invalid_faithful
):
    """Require the faithfulness judgment to be a boolean."""

    mock_client, _ = mock_gemini

    judgment = {
        "faithful": invalid_faithful,
        "unsupported_claims": [],
        "reason": "Test judgment.",
    }

    mock_client.models.generate_content.return_value.text = (
        json.dumps(judgment)
    )

    with pytest.raises(
        ValueError,
        match="Invalid faithfulness judgment",
    ):
        faithfulness_guard.evaluate_faithfulness(
            "What should I monitor?",
            "Monitor for dehydration.",
            sample_passages,
        )


@pytest.mark.parametrize(
    "invalid_claims",
    ["Unsupported claim", None, 123],
)
def test_invalid_unsupported_claims(
    mock_gemini, sample_passages, invalid_claims
):
    """Require unsupported claims to be returned as a list."""

    mock_client, _ = mock_gemini

    judgment = {
        "faithful": False,
        "unsupported_claims": invalid_claims,
        "reason": "Test judgment.",
    }

    mock_client.models.generate_content.return_value.text = (
        json.dumps(judgment)
    )

    with pytest.raises(
        ValueError,
        match="Invalid unsupported claims",
    ):
        faithfulness_guard.evaluate_faithfulness(
            "What should I monitor?",
            "Monitor for dehydration.",
            sample_passages,
        )


@pytest.mark.parametrize(
    "invalid_reason",
    [None, 123, ["reason"]],
)
def test_invalid_faithfulness_reason(
    mock_gemini, sample_passages, invalid_reason
):
    """Require the evaluator explanation to be a string."""

    mock_client, _ = mock_gemini

    judgment = {
        "faithful": True,
        "unsupported_claims": [],
        "reason": invalid_reason,
    }

    mock_client.models.generate_content.return_value.text = (
        json.dumps(judgment)
    )

    with pytest.raises(
        ValueError,
        match="Invalid faithfulness reason",
    ):
        faithfulness_guard.evaluate_faithfulness(
            "What should I monitor?",
            "Monitor for dehydration.",
            sample_passages,
        )


def test_gemini_service_failure(mock_gemini, sample_passages):
    """Propagate SDK failures to the backend error handler."""

    mock_client, _ = mock_gemini

    # Simulate an unavailable external Gemini service.
    mock_client.models.generate_content.side_effect = (
        RuntimeError("Simulated Gemini outage")
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated Gemini outage",
    ):
        faithfulness_guard.evaluate_faithfulness(
            "What should I monitor?",
            "Monitor for dehydration.",
            sample_passages,
        )
