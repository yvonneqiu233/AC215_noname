
import json
from unittest.mock import Mock

import pytest
import requests
from fastapi.testclient import TestClient

import main


@pytest.fixture
def client(monkeypatch):
    """Create an isolated backend client without cloud authentication."""

    monkeypatch.setattr(main, "RAG_AUTH_ENABLED", False)

    # Disable detailed local evaluation logging during tests.
    monkeypatch.setenv("ENABLE_RAG_EVAL_LOGGING", "false")

    return TestClient(main.app)


@pytest.fixture
def sample_passages():
    """Provide deterministic veterinary reference passages."""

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


def make_retrieval_response(passages):
    """Construct a simulated successful RAG API response."""

    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps({
        "results": passages
    }).encode("utf-8")

    return response


def read_quality_log(capsys):
    """Extract exactly one structured RAG quality event from stdout."""

    captured = capsys.readouterr()
    quality_events = []

    for line in captured.out.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            # Ignore unrelated non-JSON application output.
            continue

        if isinstance(event, dict) and event.get("event") == "rag_quality":
            quality_events.append(event)

    # Each request should produce exactly one terminal quality event.
    assert len(quality_events) == 1

    return quality_events[0]


@pytest.mark.parametrize(
    "scenario, expected",
    [
        (
            "success",
            {
                "initial_evidence_sufficient": True,
                "final_evidence_sufficient": True,
                "retry_performed": False,
                "faithful": True,
                "fallback_used": False,
                "outcome": "success",
                "http_status": 200,
            },
        ),
        (
            "empty_retrieval",
            {
                "initial_evidence_sufficient": False,
                "final_evidence_sufficient": False,
                "retry_performed": False,
                "faithful": None,
                "fallback_used": True,
                "outcome": "empty_retrieval",
                "http_status": 200,
            },
        ),
        (
            "retry_success",
            {
                "initial_evidence_sufficient": False,
                "final_evidence_sufficient": True,
                "retry_performed": True,
                "faithful": True,
                "fallback_used": False,
                "outcome": "success",
                "http_status": 200,
            },
        ),
        (
            "retry_insufficient",
            {
                "initial_evidence_sufficient": False,
                "final_evidence_sufficient": False,
                "retry_performed": True,
                "faithful": None,
                "fallback_used": True,
                "outcome": "insufficient_evidence",
                "http_status": 200,
            },
        ),
        (
            "no_relevant_passages",
            {
                "initial_evidence_sufficient": True,
                "final_evidence_sufficient": True,
                "retry_performed": False,
                "faithful": None,
                "fallback_used": True,
                "outcome": "no_relevant_passages",
                "http_status": 200,
            },
        ),
        (
            "unfaithful_answer",
            {
                "initial_evidence_sufficient": True,
                "final_evidence_sufficient": True,
                "retry_performed": False,
                "faithful": False,
                "fallback_used": True,
                "outcome": "unfaithful_answer",
                "http_status": 200,
            },
        ),
        (
            "retrieval_error",
            {
                "initial_evidence_sufficient": None,
                "final_evidence_sufficient": None,
                "retry_performed": False,
                "faithful": None,
                "fallback_used": False,
                "outcome": "service_error",
                "http_status": 503,
            },
        ),
        (
            "invalid_response",
            {
                "initial_evidence_sufficient": None,
                "final_evidence_sufficient": None,
                "retry_performed": False,
                "faithful": None,
                "fallback_used": False,
                "outcome": "service_error",
                "http_status": 502,
            },
        ),
        (
            "evidence_error",
            {
                "initial_evidence_sufficient": None,
                "final_evidence_sufficient": None,
                "retry_performed": False,
                "faithful": None,
                "fallback_used": False,
                "outcome": "service_error",
                "http_status": 503,
            },
        ),
        (
            "generation_error",
            {
                "initial_evidence_sufficient": True,
                "final_evidence_sufficient": True,
                "retry_performed": False,
                "faithful": None,
                "fallback_used": False,
                "outcome": "service_error",
                "http_status": 503,
            },
        ),
        (
            "faithfulness_error",
            {
                "initial_evidence_sufficient": True,
                "final_evidence_sufficient": True,
                "retry_performed": False,
                "faithful": None,
                "fallback_used": False,
                "outcome": "service_error",
                "http_status": 503,
            },
        ),
        (
            "retry_retrieval_error",
            {
                "initial_evidence_sufficient": False,
                "final_evidence_sufficient": None,
                "retry_performed": True,
                "faithful": None,
                "fallback_used": False,
                "outcome": "service_error",
                "http_status": 503,
            },
        ),
        (
            "retry_evaluation_error",
            {
                "initial_evidence_sufficient": False,
                "final_evidence_sufficient": None,
                "retry_performed": True,
                "faithful": None,
                "fallback_used": False,
                "outcome": "service_error",
                "http_status": 503,
            },
        ),
    ],
)
def test_rag_quality_event(
    client,
    monkeypatch,
    capsys,
    sample_passages,
    scenario,
    expected,
):
    """Verify structured monitoring across RAG execution paths."""

    sufficient = {
        "relevance_scores": [2, 0],
        "evidence_sufficient": True,
        "reason": "The first passage provides sufficient evidence.",
    }

    insufficient = {
        "relevance_scores": [0, 0],
        "evidence_sufficient": False,
        "reason": "The passages provide insufficient evidence.",
    }

    # Configure the default successful RAG workflow.
    mock_post = Mock(
        return_value=make_retrieval_response(sample_passages)
    )

    mock_evidence = Mock(return_value=sufficient)

    mock_generation = Mock(
        return_value="Monitor your dog for dehydration."
    )

    mock_faithfulness = Mock(return_value={
        "faithful": True,
        "unsupported_claims": [],
        "reason": "The answer is supported by the evidence.",
    })

    # Override the default behavior for each execution scenario.
    if scenario == "empty_retrieval":
        mock_post.return_value = make_retrieval_response([])

    elif scenario == "retry_success":
        mock_evidence.side_effect = [
            insufficient,
            sufficient,
        ]

    elif scenario == "retry_insufficient":
        mock_evidence.side_effect = [
            insufficient,
            insufficient,
        ]

    elif scenario == "no_relevant_passages":
        mock_evidence.return_value = {
            "relevance_scores": [0, 0],
            "evidence_sufficient": True,
            "reason": "Simulated inconsistent judgment.",
        }

    elif scenario == "unfaithful_answer":
        mock_faithfulness.return_value = {
            "faithful": False,
            "unsupported_claims": ["Unsupported recommendation."],
            "reason": "The answer contains unsupported claims.",
        }

    elif scenario == "retrieval_error":
        mock_post.side_effect = requests.ConnectionError(
            "Simulated RAG outage"
        )

    elif scenario == "invalid_response":
        mock_post.return_value = make_retrieval_response(
            "Invalid results"
        )

    elif scenario == "evidence_error":
        mock_evidence.side_effect = RuntimeError(
            "Simulated evidence evaluation failure"
        )

    elif scenario == "generation_error":
        mock_generation.side_effect = RuntimeError(
            "Simulated generation failure"
        )

    elif scenario == "faithfulness_error":
        mock_faithfulness.side_effect = RuntimeError(
            "Simulated faithfulness evaluation failure"
        )

    elif scenario == "retry_retrieval_error":
        mock_evidence.return_value = insufficient

        mock_post.side_effect = [
            make_retrieval_response(sample_passages),
            requests.ConnectionError("Simulated retry outage"),
        ]

    elif scenario == "retry_evaluation_error":
        mock_evidence.side_effect = [
            insufficient,
            RuntimeError("Simulated re-evaluation failure"),
        ]

    # Replace external service calls with deterministic mocks.
    monkeypatch.setattr(main.requests, "post", mock_post)
    monkeypatch.setattr(main, "evaluate_evidence", mock_evidence)
    monkeypatch.setattr(main, "generate_answer", mock_generation)
    monkeypatch.setattr(
        main,
        "evaluate_faithfulness",
        mock_faithfulness,
    )

    # Send a request through the actual FastAPI endpoint.
    response = client.post(
        "/ask",
        json={
            "question": "What should I monitor if my dog has diarrhea?",
            "top_k": 3,
        },
    )

    assert response.status_code == expected["http_status"]

    # Read and validate the structured monitoring event.
    event = read_quality_log(capsys)

    for field, expected_value in expected.items():
        assert event[field] == expected_value, (
            f"Scenario {scenario}: unexpected value for {field}"
        )

    # Validate common monitoring fields.
    assert event["event"] == "rag_quality"
    assert event["requested_top_k"] == 3

    assert isinstance(event["latency_ms"], (int, float))
    assert event["latency_ms"] >= 0

    expected_severity = (
        "INFO" if response.status_code == 200 else "ERROR"
    )

    assert event["severity"] == expected_severity

    # Quality logs should not expose raw user content or evidence.
    sensitive_fields = {
        "question",
        "answer",
        "raw_answer",
        "passages",
        "retrieval_evaluation",
        "faithfulness_evaluation",
    }

    assert sensitive_fields.isdisjoint(event.keys())


def test_rag_quality_unexpected_internal_error(
    monkeypatch,
    capsys,
):
    """Ensure unexpected application failures still emit a quality event."""

    monkeypatch.setattr(
        main,
        "run_rag_workflow",
        Mock(side_effect=RuntimeError("Unexpected application error")),
    )

    # Return the HTTP 500 response instead of re-raising the exception.
    client = TestClient(
        main.app,
        raise_server_exceptions=False,
    )

    response = client.post(
        "/ask",
        json={
            "question": "What should I monitor?",
            "top_k": 3,
        },
    )

    assert response.status_code == 500

    event = read_quality_log(capsys)

    assert event["outcome"] == "internal_error"
    assert event["severity"] == "ERROR"
    assert event["http_status"] == 500
    assert event["initial_evidence_sufficient"] is None
    assert event["final_evidence_sufficient"] is None
    assert event["faithful"] is None
