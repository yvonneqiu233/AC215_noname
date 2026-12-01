"""Catch invalid citation IDs independently of the LLM faithfulness judge."""
import pytest

from health_context import citation_errors

CONTEXT = {"records": [{"id": 4}, {"id": 5}, {"id": 6}]}


def test_record_ids_cannot_masquerade_as_veterinary_sources():
    assert citation_errors("Recorded changes [4, 5, 6]. Reference advice [1].", 2, CONTEXT)


def test_correct_namespaces_and_numeric_groups_pass():
    assert citation_errors("Observations [Record 4], [Record 5]. Advice [1, 2].", 2, CONTEXT) == []


@pytest.mark.parametrize("citation", ["[Record 99]", "[Record 4, 5]", "[Records 4–6]", "[0]", "[1-2]"])
def test_invalid_citations_are_reported(citation):
    assert citation_errors(citation, 2, CONTEXT)


def test_record_only_answer_does_not_need_veterinary_sources():
    assert citation_errors("Observations [Record 4].", 0, CONTEXT) == []
    assert citation_errors("Observations [1].", 0, CONTEXT)


def test_no_health_context_cannot_cite_a_record():
    assert citation_errors("Observation [Record 4].", 2, None)
    assert citation_errors("General information [2].", 2, None) == []


def test_unrelated_bracketed_text_is_not_a_numeric_citation():
    assert citation_errors("[optional]", 2, CONTEXT) == []
