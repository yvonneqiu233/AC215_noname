"""Fallback output remains useful without inventing medical conclusions."""
import pytest

from health_context import record_summary_fallback


def record(record_id=1, label="SoftPoop", status="success"):
    return {"id": record_id, "observation_date": "2026-11-30", "appetite": "Reduced",
            "activity": "Normal", "stool_consistency": "Diarrhoea", "notes": "Three stools",
            "image_analysis": {"status": status, "predicted_label": label}}


def test_summary_preserves_conflicting_observations_and_predictions():
    answer = record_summary_fallback({"records": [record()]})
    assert "stool: Diarrhoea" in answer
    assert "Image model prediction: **SoftPoop**" in answer
    assert "[Record 1]" in answer
    assert "Three stools" in answer
    assert "neither overrides the other" in answer
    assert "do not establish a diagnosis" in answer


@pytest.mark.parametrize("status", ["no_image", "not_analyzed", "failed"])
def test_missing_analysis_does_not_reuse_a_label(status):
    answer = record_summary_fallback({"records": [record(status=status)]})
    assert "No available classification" in answer
    assert "SoftPoop" not in answer


def test_summary_labels_limited_scope():
    answer = record_summary_fallback({"records": [record(i) for i in range(1, 6)]})
    assert "latest 3 of the 5" in answer
    assert "[Record 1]" not in answer and "[Record 2]" not in answer
    assert answer.index("[Record 3]") < answer.index("[Record 5]")


def test_notes_are_escaped_and_truncation_is_visible():
    row = record()
    row["notes"] = "[click](https://example.com) <script>" + "x" * 250
    answer = record_summary_fallback({"records": [row]})
    assert "[click](https://example.com)" not in answer
    assert "<script>" not in answer
    assert "Owner note (excerpt)" in answer


def test_no_records_cannot_generate_summary():
    with pytest.raises(ValueError):
        record_summary_fallback({"records": []})


def test_fallback_reports_exact_weight_change():
    first = record(4)
    first.update(observation_date="2026-11-28", weight_kg=3.0)

    last = record(6)
    last.update(observation_date="2026-11-30", weight_kg=2.87)

    answer = record_summary_fallback({"records": [first, last]})

    assert "Recorded weight change: -0.13 kg" in answer
    assert "3.0 kg [Record 4]" in answer
    assert "2.87 kg [Record 6]" in answer


@pytest.mark.parametrize(
    "last_date,last_weight",
    [
        ("2026-11-30", 2.87),
        ("2026-12-01", None),
    ],
)
def test_fallback_does_not_invent_weight_trend(last_date, last_weight):
    first = record(1)
    first["weight_kg"] = 3.0

    last = record(2)
    last.update(
        observation_date=last_date,
        weight_kg=last_weight,
    )

    answer = record_summary_fallback({"records": [first, last]})

    assert "Weight change across dates cannot be determined" in answer
    assert "Recorded weight change:" not in answer


def test_fallback_weight_comparison_respects_latest_three_scope():
    rows = []

    for i in range(1, 6):
        row = record(i)
        row.update(
            observation_date=f"2026-11-{20 + i}",
            weight_kg=float(i),
        )
        rows.append(row)

    answer = record_summary_fallback({"records": rows})

    assert "Recorded weight change: 2.0 kg" in answer
    assert "[Record 1]" not in answer
    assert "[Record 2]" not in answer
