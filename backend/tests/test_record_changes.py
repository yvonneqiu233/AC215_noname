"""Deterministic comparisons must not invent trends from sparse observations."""
import json

import pytest

from health_context import compute_record_changes, context_text


def record(number, day, **overrides):
    row = {"id": number, "observation_date": day, "appetite": "Reduced",
           "activity": "Reduced", "stool_consistency": "Unknown", "weight_kg": None,
           "image_analysis": {"status": "no_image"}}
    row.update(overrides)
    return row


def image(label, status="success"):
    return {"status": status, "predicted_label": label}


def test_current_example_exact_weight_unchanged_categories_gap_and_conflict():
    rows = [
        record(4, "2026-11-28", weight_kg=3.0, stool_consistency="Formed", image_analysis=image("Normal")),
        record(5, "2026-11-29", weight_kg=3.0, image_analysis=image("SoftPoop")),
        record(6, "2026-12-01", weight_kg=2.87, stool_consistency="SoftPoop", image_analysis=image("Diarrhoea")),
    ]
    result = compute_record_changes(list(reversed(rows)))
    assert result["weight"]["delta_kg"] == "-0.13"
    assert result["weight"]["first"]["record_id"] == 4
    assert result["weight"]["last"]["record_id"] == 6
    for field in ("appetite", "activity"):
        assert result["categories"][field]["pattern"] == "unchanged_recorded_category"
        assert [v["value"] for v in result["categories"][field]["observations"]] == ["Reduced"] * 3
    assert result["categories"]["stool_consistency"]["unavailable_record_ids"] == [5]
    assert result["gaps_between_recorded_days"] == [
        {"after": "2026-11-29", "before": "2026-12-01", "days_without_supplied_records": 1}
    ]
    assert [v["comparison"] for v in result["owner_model_comparisons"]] == [
        "same_category", "not_comparable", "different_categories"
    ]
    assert result["latest_owner_model_comparison"]["record_id"] == 6
    # The same serialized context is supplied to generation and both judges.
    assert '"delta_kg": "-0.13"' in context_text({"observed_changes": result})
    json.dumps(result, allow_nan=False)


def test_matching_endpoints_do_not_hide_intermediate_change():
    result = compute_record_changes([
        record(1, "2026-11-28", appetite="Normal"),
        record(2, "2026-11-29", appetite="Reduced"),
        record(3, "2026-11-30", appetite="Normal"),
    ])["categories"]["appetite"]
    assert result["pattern"] == "different_categories_recorded"
    assert result["matching_endpoints_with_intermediate_difference"] is True


def test_same_day_values_are_not_a_longitudinal_trend():
    result = compute_record_changes([
        record(2, "2026-11-28", appetite="Normal", weight_kg=3),
        record(1, "2026-11-28", weight_kg=2.9),
    ])
    assert result["categories"]["appetite"]["pattern"] == "same_day_only"
    assert result["weight"]["pattern"] == "same_day_only"
    assert result["same_day_records"] == [{"date": "2026-11-28", "record_ids": [1, 2]}]
    assert result["gaps_between_recorded_days"] == []


@pytest.mark.parametrize("value", [None, 0, -1, True, "bad", float("nan"), float("inf")])
def test_unavailable_weight_is_not_zero_or_a_change(value):
    result = compute_record_changes([
        record(1, "2026-11-28", weight_kg=value),
        record(2, "2026-11-29", weight_kg=3),
    ])["weight"]
    assert result["pattern"] == "insufficient_observations"
    assert result["delta_kg"] is None
    assert result["unavailable_record_ids"] == [1]


def test_missing_and_unrecognized_categories_are_not_imputed():
    result = compute_record_changes([
        record(1, "2026-11-28", appetite="Unknown", stool_consistency="Loose", image_analysis=image("Normal")),
        record(2, "2026-11-29", stool_consistency="Soft", image_analysis=image("SoftPoop")),
        record(3, "2026-11-30", appetite="unexpected", image_analysis=image("Diarrhoea", "failed")),
    ])
    assert result["categories"]["appetite"]["pattern"] == "insufficient_observations"
    assert result["categories"]["appetite"]["unavailable_record_ids"] == [1, 3]
    assert result["owner_model_comparisons"][0]["comparison"] == "not_comparable"
    assert result["owner_model_comparisons"][1]["comparison"] == "same_category"
    assert result["latest_owner_model_comparison"]["comparison"] == "not_comparable"
    assert result["latest_owner_model_comparison"]["model_value"] is None


def test_empty_records_have_no_trend_or_latest_comparison():
    result = compute_record_changes([])
    assert result["distinct_recorded_days"] == 0
    assert result["latest_owner_model_comparison"] is None
    assert result["categories"]["appetite"]["pattern"] == "insufficient_observations"
    assert result["weight"]["delta_kg"] is None
