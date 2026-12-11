
"""Unit tests for grounded answer generation using Gemini."""

from unittest.mock import Mock

import pytest

import llm


@pytest.fixture
def sample_passages():
    """Provide fixed veterinary evidence without calling the RAG API."""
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
    """Replace the external Gemini SDK with a controlled mock."""

    # Set test-only environment variables.
    monkeypatch.setenv("GCP_PROJECT", "test-project")
    monkeypatch.setenv("GCP_LOCATION", "global")

    mock_client = Mock()
    mock_constructor = Mock(return_value=mock_client)

    # Prevent real Vertex AI connections and authentication.
    monkeypatch.setattr(
        llm.genai,
        "Client",
        mock_constructor,
    )

    return mock_client, mock_constructor


def test_generate_answer_success(mock_gemini, sample_passages):
    """Generate an answer and verify the complete Gemini request."""

    mock_client, mock_constructor = mock_gemini

    expected_answer = "Monitor your dog for dehydration [1]."

    # Simulate a successful Gemini response.
    mock_client.models.generate_content.return_value.text = (
        expected_answer
    )

    question = "What should I monitor if my dog has diarrhea?"

    result = llm.generate_answer(question, sample_passages)

    # Return the generated answer without modifying its content.
    assert result == expected_answer

    # Verify the Vertex AI client configuration.
    mock_constructor.assert_called_once_with(
        vertexai=True,
        project="test-project",
        location="global",
    )

    generate_mock = mock_client.models.generate_content
    generate_mock.assert_called_once()

    request = generate_mock.call_args.kwargs

    assert request["model"] == llm.MODEL_NAME

    prompt = request["contents"]

    # The user's question must appear in the generation prompt.
    assert question in prompt

    # Preserve passage numbering, source names, pages, and text.
    for i, passage in enumerate(sample_passages, start=1):
        expected_context = (
            f"[{i}] Source: {passage['source']}, "
            f"page {passage['page']}\n"
            f"{passage['text']}"
        )

        assert expected_context in prompt

    # Verify that the prompt requests evidence-grounded citations.
    assert (
        "Cite the relevant passages by their source numbers."
        in prompt
    )

    # Verify generation parameters and safety instructions.
    config = request["config"]

    assert config.system_instruction == llm.SYSTEM_INSTRUCTION
    assert config.temperature == pytest.approx(0.2)
    assert config.max_output_tokens == 1000


def test_generate_answer_without_passages(mock_gemini):
    """Verify prompt construction when no passages are provided."""

    mock_client, _ = mock_gemini

    expected_answer = "There is insufficient evidence to answer."

    mock_client.models.generate_content.return_value.text = (
        expected_answer
    )

    result = llm.generate_answer(
        "What should I monitor?",
        [],
    )

    assert result == expected_answer

    # Explicitly communicate the absence of retrieved evidence.
    request = (
        mock_client.models.generate_content.call_args.kwargs
    )

    assert "No passages retrieved." in request["contents"]


@pytest.mark.parametrize(
    "response_text",
    ["", None],
    ids=["empty-string", "missing-text"],
)
def test_generate_answer_empty_response(
    mock_gemini, sample_passages, response_text
):
    """Reject empty or missing answers from Gemini."""

    mock_client, _ = mock_gemini

    mock_client.models.generate_content.return_value.text = (
        response_text
    )

    with pytest.raises(
        RuntimeError,
        match="Gemini returned no answer",
    ):
        llm.generate_answer(
            "What should I monitor?",
            sample_passages,
        )


def test_generate_answer_service_failure(
    mock_gemini, sample_passages
):
    """Propagate external SDK failures to the backend."""

    mock_client, _ = mock_gemini

    # Simulate an unavailable Gemini service.
    mock_client.models.generate_content.side_effect = (
        RuntimeError("Simulated Gemini outage")
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated Gemini outage",
    ):
        llm.generate_answer(
            "What should I monitor?",
            sample_passages,
        )


def test_generate_answer_missing_project(
    mock_gemini, monkeypatch, sample_passages
):
    """Fail before connecting to Vertex AI if GCP_PROJECT is missing."""

    _, mock_constructor = mock_gemini

    # Simulate an incorrectly configured deployment environment.
    monkeypatch.delenv("GCP_PROJECT", raising=False)

    with pytest.raises(KeyError, match="GCP_PROJECT"):
        llm.generate_answer(
            "What should I monitor?",
            sample_passages,
        )

    # Missing configuration should prevent client initialization.
    mock_constructor.assert_not_called()


def test_generate_answer_default_location(
    mock_gemini, monkeypatch, sample_passages
):
    """Use the global Vertex AI location when none is configured."""

    mock_client, mock_constructor = mock_gemini

    # Remove the optional location environment variable.
    monkeypatch.delenv("GCP_LOCATION", raising=False)

    mock_client.models.generate_content.return_value.text = (
        "Monitor for dehydration [1]."
    )

    llm.generate_answer(
        "What should I monitor?",
        sample_passages,
    )

    # Verify the default location defined in production code.
    mock_constructor.assert_called_once_with(
        vertexai=True,
        project="test-project",
        location="global",
    )


def test_generate_answer_custom_location(
    mock_gemini, monkeypatch, sample_passages
):
    """Respect a deployment-specific Vertex AI location."""

    mock_client, mock_constructor = mock_gemini

    monkeypatch.setenv("GCP_LOCATION", "us-east1")

    mock_client.models.generate_content.return_value.text = (
        "Monitor for dehydration [1]."
    )

    llm.generate_answer(
        "What should I monitor?",
        sample_passages,
    )

    # Verify that the configured location overrides the default.
    mock_constructor.assert_called_once_with(
        vertexai=True,
        project="test-project",
        location="us-east1",
    )
