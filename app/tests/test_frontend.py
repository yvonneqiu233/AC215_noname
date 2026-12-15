
"""Component tests for the PawGuide Streamlit frontend.

Run the real Streamlit application with mocked backend HTTP
responses. No backend server or cloud credentials are required.
"""

from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

import puppy_profiles
from streamlit.testing.v1 import AppTest

APP_FILE = Path(__file__).resolve().parents[1] / "main.py"
API_URL = "http://test-backend:8000"


# --------------------------------------------------
# 1. Shared fixtures and helpers
# --------------------------------------------------

def make_response(payload):
    response = Mock()
    response.json.return_value = payload
    return response


@pytest.fixture
def api(monkeypatch):
    """Mock all backend HTTP requests."""

    monkeypatch.setenv("PAWGUIDE_API_URL", API_URL)

    state = {
        "records": [],
        "health_error": None,
        "records_error": None,
        "post_error": None,
        "answer": {
            "answer": "Monitor hydration and appetite [1].",
            "passages": [
                {
                    "source": "veterinary_book.pdf",
                    "page": 42,
                    "text": "Monitor hydration in puppies.",
                }
            ],
        },
    }

    state["profile"] = ("personal_puppy", "Maple")
    def browser_picker(**kwargs):
        selected = state["profile"]
        return SimpleNamespace(profile={"id": selected[0], "name": selected[1]} if selected else None)
    monkeypatch.setattr(puppy_profiles, "_picker", browser_picker)

    def fake_get(url, **kwargs):
        if url == f"{API_URL}/health":
            if state["health_error"]:
                raise state["health_error"]

            return make_response({"status": "ok"})

        if url.endswith("/avatar"):
            response = make_response({})
            response.status_code = 404
            return response

        if url.startswith(f"{API_URL}/records/"):
            if state["records_error"]:
                raise state["records_error"]

            return make_response({
                "records": state["records"]
            })

        raise AssertionError(f"Unexpected GET request: {url}")

    def fake_post(url, **kwargs):
        if state["post_error"]:
            raise state["post_error"]

        if url == f"{API_URL}/records":
            record_id = max((r["id"] for r in state["records"]), default=100) + 1
            state["records"].append({**kwargs["json"], "id": record_id, "has_image": False})
            return make_response({"record_id": record_id})

        if url == f"{API_URL}/ask":
            return make_response(state["answer"])

        raise AssertionError(f"Unexpected POST request: {url}")

    state["get"] = Mock(side_effect=fake_get)
    state["post"] = Mock(side_effect=fake_post)

    monkeypatch.setattr(requests, "get", state["get"])
    monkeypatch.setattr(requests, "post", state["post"])

    return state


def run_app():
    """Execute the real Streamlit application."""
    at = AppTest.from_file(
        str(APP_FILE),
        default_timeout=30,
    ).run()

    assert not at.exception

    return at


def widget(elements, label):
    """Locate a widget by its visible label."""
    return next(
        element
        for element in elements
        if element.label == label
    )


def contains(elements, text):
    """Check whether a rendered element contains text."""
    return any(
        text in str(element.value)
        for element in elements
    )


def ask_question(at, question):
    widget(
        at.text_area,
        "Ask PawGuide",
    ).set_value(question)

    widget(
        at.button,
        "Ask PawGuide",
    ).click().run()

    assert not at.exception

    return at


def save_checkin(at):
    if any(b.label == "Add first check-in" for b in at.button):
        widget(at.button, "Add first check-in").click().run()
    widget(
        at.button,
        "Save Check-in",
    ).click().run()

    assert not at.exception

    return at


@pytest.fixture
def sample_record():
    return {
        "id": 101,
        "puppy_id": "personal_puppy",
        "observation_date": date.today().isoformat(),
        "age_weeks": 12,
        "weight_kg": 4.5,
        "appetite": "Normal",
        "activity": "Normal",
        "stool_consistency": "Formed",
        "notes": "Eating well",
        "has_image": False,
    }


# --------------------------------------------------
# 2. Application startup and backend connectivity
# --------------------------------------------------

def test_application_renders(api):
    at = run_app()

    assert len(at.tabs) == 2

    assert [tab.label for tab in at.tabs] == ["Journal", "Ask PawGuide"]


def test_healthy_backend_has_no_status_banner(api):
    at = run_app()

    assert not contains(at.success, "Backend connected")

    api["get"].assert_any_call(
        f"{API_URL}/health",
        timeout=3,
    )


def test_backend_disconnected(api):
    api["health_error"] = requests.ConnectionError(
        "Backend unavailable"
    )

    at = run_app()

    assert contains(at.error, "Backend disconnected")
    assert len(at.tabs) == 2


def test_initial_render_does_not_write_records(api):
    run_app()

    api["post"].assert_not_called()


def test_empty_health_history(api):
    at = run_app()

    assert contains(
        at.caption,
        "No previous check-ins found.",
    )

    api["get"].assert_any_call(
        f"{API_URL}/records/personal_puppy",
        timeout=10,
    )


@pytest.mark.parametrize(
    "error",
    [
        requests.ConnectionError("Connection failed"),
        requests.Timeout("Request timed out"),
        ValueError("Invalid JSON"),
        KeyError("records"),
    ],
)
def test_health_records_error(api, error):
    api["records_error"] = error

    at = run_app()

    assert contains(
        at.error,
        "Unable to load health records",
    )

    assert len(at.tabs) == 2


# --------------------------------------------------
# 3. Daily health check-in
# --------------------------------------------------

def test_default_checkin_payload(api):
    at = save_checkin(run_app())

    api["post"].assert_called_once_with(
        f"{API_URL}/records",
        json={
            "puppy_id": "personal_puppy",
            "observation_date": date.today().isoformat(),
            "age_weeks": 12,
            "weight_kg": None,
            "appetite": "Unknown",
            "activity": "Unknown",
            "stool_consistency": "Unknown",
            "notes": "",
        },
        timeout=10,
    )

    assert contains(
        at.success,
        "Health check-in saved!",
    )

    assert contains(at.success, "Record ID: 101")
    assert any("Record #101" in row.label for row in at.expander)
    assert any(button.label == "Add another check-in" for button in at.button)
    assert not any(button.label == "Save Check-in" for button in at.button)


def test_custom_checkin_payload(api):
    at = run_app()

    widget(
        at.date_input,
        "Journal date",
    ).set_value(date(2026, 11, 27)).run()
    widget(at.button, "Add check-in for Nov 27").click().run()

    widget(
        at.number_input,
        "Age (weeks)",
    ).set_value(16)

    widget(
        at.number_input,
        "Weight (kg)",
    ).set_value(5.2)

    widget(
        at.button_group,
        "Appetite",
    ).select("Reduced")

    widget(
        at.button_group,
        "Activity level",
    ).select("Normal")

    widget(
        at.button_group,
        "Stool consistency (owner observation)",
    ).select("LackOfWater")

    widget(
        at.text_area,
        "Additional observations",
    ).set_value("  Hard stool this morning.  ")

    save_checkin(at)

    api["post"].assert_called_once_with(
        f"{API_URL}/records",
        json={
            "puppy_id": "personal_puppy",
            "observation_date": "2026-11-27",
            "age_weeks": 16,
            "weight_kg": 5.2,
            "appetite": "Reduced",
            "activity": "Normal",
            "stool_consistency": "LackOfWater",
            "notes": "Hard stool this morning.",
        },
        timeout=10,
    )


def test_checkin_backend_failure(api):
    api["post_error"] = requests.ConnectionError(
        "Backend unavailable"
    )

    at = save_checkin(run_app())

    assert contains(
        at.error,
        "Unable to confirm that your check-in was saved",
    )

    assert not contains(
        at.success,
        "Health check-in saved!",
    )


# --------------------------------------------------
# 4. Health overview and history
# --------------------------------------------------

def test_health_overview_metrics(api, sample_record):
    api["records"] = [sample_record]

    at = run_app()

    metrics = {
        metric.label: metric.value
        for metric in at.metric
    }

    assert metrics["Latest check-in"] == date.today().isoformat()
    assert metrics["Latest Appetite"] == "Normal"
    assert metrics["Weight at check-in"] == "4.5 kg"
    assert contains(at.caption, "another day")

    assert len(at.dataframe) >= 1


def test_latest_record_selected_correctly(
    api,
    sample_record,
):
    older = {
        **sample_record,
        "id": 100,
        "observation_date": (date.today() - timedelta(days=1)).isoformat(),
        "appetite": "Normal",
    }

    newer = {
        **sample_record,
        "id": 102,
        "observation_date": date.today().isoformat(),
        "appetite": "Reduced",
        "activity": "Reduced",
    }

    # Supply records in ascending order to test UI sorting.
    api["records"] = [older, newer]

    at = run_app()

    metrics = {
        metric.label: metric.value
        for metric in at.metric
    }

    assert metrics["Latest check-in"] == date.today().isoformat()
    assert metrics["Latest Appetite"] == "Reduced"
    assert metrics["Weight at check-in"] == "4.5 kg"

    assert "Record #102" in next(e.label for e in at.expander if "Record #" in e.label)


def test_history_displays_record(api, sample_record):
    api["records"] = [sample_record]

    at = run_app()

    assert "Record #101" in next(e.label for e in at.expander if "Record #" in e.label)

    assert contains(at.markdown, "12 weeks")
    assert contains(at.markdown, "4.50 kg")
    assert contains(at.markdown, "Eating well")

    assert contains(
        at.caption,
        "No stool photograph attached",
    )


def test_missing_optional_measurements(
    api,
    sample_record,
):
    api["records"] = [
        {
            **sample_record,
            "age_weeks": None,
            "weight_kg": None,
            "notes": None,
        }
    ]

    at = run_app()

    assert contains(
        at.info,
        "No weight measurements have been recorded.",
    )

    assert contains(at.markdown, "Age:** Not recorded")
    assert contains(at.markdown, "Weight:** Not recorded")
    assert contains(at.markdown, "Additional notes:** None")


# --------------------------------------------------
# 5. PawGuide Assistant
# --------------------------------------------------

@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question(api, question):
    at = ask_question(run_app(), question)

    assert contains(
        at.warning,
        "Please enter a question.",
    )

    api["post"].assert_not_called()


def test_assistant_request_contract(api):
    ask_question(
        run_app(),
        "  What causes puppy diarrhea?  ",
    )

    api["post"].assert_called_once_with(
        f"{API_URL}/ask",
        json={
            "question": "What causes puppy diarrhea?",
            "top_k": 3,
            "puppy_id": "personal_puppy",
        },
        timeout=120,
    )


def test_assistant_displays_answer_and_sources(api):
    at = ask_question(
        run_app(),
        "What should I monitor?",
    )

    assert contains(
        at.subheader,
        "PawGuide's Answer",
    )

    assert contains(
        at.markdown,
        "Monitor hydration and appetite [1].",
    )

    assert any(
        "[1] veterinary_book.pdf (Page 42)"
        in expander.label
        for expander in at.expander
    )

    assert contains(
        at.markdown,
        "Monitor hydration in puppies.",
    )


def test_assistant_no_supporting_passages(api):
    api["answer"] = {
        "answer": "Please consult a veterinarian.",
        "passages": [],
    }

    at = ask_question(
        run_app(),
        "Unknown medical condition",
    )

    assert contains(
        at.markdown,
        "Please consult a veterinarian.",
    )

    assert contains(
        at.info,
        "No supporting veterinary passages were found.",
    )


def test_assistant_missing_source_metadata(api):
    api["answer"] = {
        "answer": "Example answer.",
        "passages": [{"text": "Example passage."}],
    }

    at = ask_question(run_app(), "Example question")

    assert any(
        "Unknown source (Page Unknown)" in expander.label
        for expander in at.expander
    )


@pytest.mark.parametrize(
    "error",
    [
        requests.ConnectionError("Connection failed"),
        requests.Timeout("Request timed out"),
        requests.HTTPError("503 Service Unavailable"),
    ],
)
def test_assistant_backend_failure(api, error):
    api["post_error"] = error

    at = ask_question(run_app(), "Example question")

    assert contains(
        at.error,
        "PawGuide is temporarily unable to answer your question",
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"answer": "Missing passages"},
        {"passages": []},
        None,
    ],
)
def test_assistant_invalid_response(api, payload):
    api["answer"] = payload

    at = ask_question(run_app(), "Example question")

    assert contains(
        at.error,
        "PawGuide received an unexpected response",
    )


def test_assistant_uses_selected_puppy(api):
    at = run_app()
    api["profile"] = ("puppy_two", "Birch")
    at.run()
    ask_question(at, "How has appetite changed?")
    assert api["post"].call_args.kwargs["json"]["puppy_id"] == "puppy_two"


def test_record_fallback_is_identified_as_partial_answer(api):
    api["answer"]["answer_mode"] = "record_summary_fallback"
    at = ask_question(run_app(), "What changed and what should I do?")
    assert contains(at.caption, "could not verify a veterinary answer")


@pytest.mark.parametrize("has_records", [True, False])
def test_assistant_displays_health_context(api, has_records):
    api["answer"]["health_context"] = {
        "puppy_id": "personal_puppy", "window_start": "2026-11-01",
        "window_end": "2026-11-30", "record_count": int(has_records),
        "has_more_records": has_records,
        "records": [{"id": 17, "observation_date": "2026-11-30",
                     "notes": "Three stools", "image_analysis": {"predicted_label": "SoftPoop"}}]
        if has_records else [],
    }
    at = ask_question(run_app(), "What should I monitor?")
    assert contains(at.caption, "2026-11-01 to 2026-11-30")
    if has_records:
        assert any(e.label == "View 1 check-in" for e in at.expander)
        assert contains(at.markdown, "Record 17")
        assert contains(at.markdown, "Three stools")
        assert contains(at.markdown, "Soft")
        assert not at.json
        assert contains(at.info, "latest 14")
    else:
        assert contains(at.info, "No recent check-ins")


def test_assistant_error_does_not_expose_internal_details(api):
    internal_url = "http://backend:8000/ask"
    api["post_error"] = requests.HTTPError(
        f"503 Server Error for url: {internal_url}"
    )

    at = ask_question(run_app(), "Example question")

    assert contains(
        at.error,
        "PawGuide is temporarily unable to answer your question",
    )
    assert not contains(at.error, internal_url)
    assert not contains(at.error, "503 Server Error")


@pytest.mark.parametrize(
    "pattern,delta,expected",
    [
        ("recorded_endpoint_difference", "-0.13", "-0.13 kg"),
        ("insufficient_observations", None, "Unavailable"),
        ("same_day_only", "-0.13", "Unavailable"),
    ],
)
def test_assistant_displays_deterministic_changes(
    api, pattern, delta, expected
):
    api["answer"]["health_context"] = {
        "puppy_id": "personal_puppy",
        "window_start": "2026-11-01",
        "window_end": "2026-11-30",
        "record_count": 2,
        "has_more_records": False,
        "records": [
            {"id": 17, "observation_date": "2026-11-28"},
            {"id": 18, "observation_date": "2026-11-30"},
        ],
        "observed_changes": {
            "distinct_recorded_days": 2,
            "weight": {
                "pattern": pattern,
                "delta_kg": delta,
                "first": {"value": "3.00"},
                "last": {"value": "2.87"},
            },
            "categories": {
                "appetite": {
                    "pattern": "unchanged_recorded_category",
                    "observations": [
                        {"value": "Reduced"},
                        {"value": "Reduced"},
                    ],
                },
            },
        },
    }

    at = ask_question(run_app(), "How has my puppy changed?")

    assert contains(at.subheader, "Recorded Health Changes")

    metrics = {m.label: m.value for m in at.metric}

    assert metrics["Weight change"] == expected
    assert metrics["Recorded days"] == "2"
    assert contains(at.markdown, "Reduced → Reduced")
    assert not at.error


def test_upload_displays_appearance_without_probability(api):
    api["post"].side_effect = [
        make_response({"record_id": 101}),
        make_response({"analysis": {
            "status": "success", "predicted_label": "LackOfWater",
            "class_probabilities": {"LackOfWater": 0.9876},
        }}),
    ]
    at = run_app()
    widget(at.button, "Add first check-in").click().run()
    widget(at.file_uploader, "Upload stool photograph (optional)").set_value(("sample.jpg", b"test image", "image/jpeg"))
    save_checkin(at)
    assert contains(at.markdown, "Your observation")
    assert contains(at.markdown, "Hard or dry")
    assert not contains(at.markdown, "0.9876")
    assert not at.json


def test_history_displays_appearance_without_probability(api, sample_record):
    api["records"] = [{
        **sample_record, "has_image": True, "analysis_status": "success",
        "predicted_label": "SoftPoop", "class_probabilities": {"SoftPoop": 0.9876},
    }]
    original_get = api["get"].side_effect

    def get_with_photo(url, **kwargs):
        if url.endswith("/image"):
            response = make_response({})
            response.content = (APP_FILE.parent / "assets" / "puppy-avatar.webp").read_bytes()
            return response
        return original_get(url, **kwargs)

    api["get"].side_effect = get_with_photo
    at = run_app()
    assert contains(at.markdown, "**Photo analysis:** Soft")
    assert not contains(at.markdown, "0.9876")
    assert not at.json


def test_avatar_upload_targets_selected_puppy(api, monkeypatch):
    put = Mock(return_value=make_response({}))
    monkeypatch.setattr(requests, "put", put)
    at = run_app()
    api["profile"] = ("snowball", "Snowball")
    at.run()
    photo = (APP_FILE.parent / "assets" / "puppy-avatar.webp").read_bytes()
    widget(at.file_uploader, "Change profile photo").set_value(("puppy.webp", photo, "image/webp"))
    widget(at.button, "Save photo").click().run()
    assert not at.exception
    put.assert_called_once_with(
        f"{API_URL}/puppies/snowball/avatar", files={"file": ("puppy.webp", photo, "image/webp")}, timeout=20
    )
    assert contains(at.success, "Profile photo saved")
    assert not contains(at.caption, "This prototype has no user accounts")

def test_select_week_day_loads_records_and_sets_new_checkin_date(api, sample_record):
    yesterday = date.today() - timedelta(days=1)
    api["records"] = [{**sample_record, "observation_date": yesterday.isoformat()}]
    at = run_app()
    at.radio[0].set_value(yesterday.isoformat()).run()
    assert not at.exception
    assert contains(at.markdown, "Eating well")
    widget(at.button, "Add another check-in").click().run()
    assert at.date_input[0].value == yesterday
    save_checkin(at)
    assert api["post"].call_args.kwargs["json"]["observation_date"] == yesterday.isoformat()
    at.radio[0].set_value(date.today().isoformat()).run()
    assert at.date_input[0].value == date.today()
    assert contains(at.caption, "No check-ins recorded.")

@pytest.mark.parametrize("location", ["sidebar", "mobile"])
def test_history_opens_older_day_outside_week_and_trend_window(api, sample_record, location):
    old = (date.today() - timedelta(days=40)).isoformat()
    api["records"] = [{**sample_record, "observation_date": old}]
    at = run_app()
    at.button(key=f"{location}_personal_puppy_{old}").click().run()
    assert not at.exception
    assert at.radio[0].value is None
    assert contains(at.markdown, "Eating well")
    assert contains(at.info, "No check-ins in the last 30 days")
    widget(at.button, "Add another check-in").click().run()
    assert at.date_input[0].value.isoformat() == old


def test_trend_question_is_prefilled_without_sending(api, sample_record):
    api["records"] = [sample_record]
    at = run_app()
    widget(at.button, "Ask about these changes").click().run()
    assert not at.exception
    assert at.session_state["journal_navigation"] == "Ask PawGuide"
    assert "Maple" in widget(at.text_area, "Ask PawGuide").value
    api["post"].assert_not_called()


@pytest.mark.parametrize("location", ["sidebar", "mobile"])
def test_history_navigation_from_ask(api, sample_record, location):
    earlier = (date.today() - timedelta(days=3)).isoformat()
    api["records"] = [{**sample_record, "observation_date": earlier}]
    at = run_app()
    widget(at.button, "Ask about these changes").click().run()
    assert at.session_state["journal_navigation"] == "Ask PawGuide"
    assert contains(at.sidebar.header, "History")
    at.button(key=f"{location}_personal_puppy_{earlier}").click().run()
    assert not at.exception
    assert at.session_state["journal_navigation"] == "Journal"
    assert at.radio[0].value == earlier
    assert contains(at.markdown, "Eating well")

def test_cancel_backfill_keeps_date_and_does_not_save(api):
    day = date.today() - timedelta(days=12)
    at = run_app()
    at.date_input[0].set_value(day).run()
    widget(at.button, f"Add check-in for {day:%b %d}").click().run()
    widget(at.text_area, "Additional observations").set_value("Unsaved draft")
    widget(at.button, "Cancel").click().run()
    assert not at.exception
    assert at.date_input[0].value == day
    assert not any(button.label == "Save Check-in" for button in at.button)
    api["post"].assert_not_called()


def test_delete_requires_confirmation_and_refreshes_journal(api, sample_record, monkeypatch):
    api["records"] = [sample_record]
    def delete_record(url, **kwargs):
        api["records"].clear()
        return make_response({})
    delete = Mock(side_effect=delete_record)
    monkeypatch.setattr(requests, "delete", delete)
    at = run_app()
    widget(at.button, "Delete check-in").click().run()
    widget(at.button, "Keep check-in").click().run()
    delete.assert_not_called()
    widget(at.button, "Delete check-in").click().run()
    widget(at.button, "Delete permanently").click().run()
    delete.assert_called_once_with(f"{API_URL}/puppies/personal_puppy/records/{sample_record['id']}", timeout=15)
    assert not at.exception
    assert not any(button.label == "Delete check-in" for button in at.button)

def test_welcome_waits_for_a_journal(api):
    api["profile"] = None
    at = run_app()
    assert not at.tabs
    api["get"].assert_not_called()
    api["post"].assert_not_called()


def test_demo_is_read_only_and_opens_latest_record(api, sample_record):
    api["profile"] = ("puppy_001", "Mochi")
    api["records"] = [{**sample_record, "puppy_id": "puppy_001", "observation_date": "2026-12-08"}]
    at = run_app()
    assert contains(at.header, "December 08, 2026")
    assert contains(at.markdown, "Eating well")
    assert not at.file_uploader
    assert not any(b.label.startswith(("Add", "Save", "Delete")) for b in at.button)
    assert "Mochi on December 8" in widget(at.text_area, "Ask PawGuide").proto.placeholder
    ask_question(at, "What did Mochi record?")
    assert api["post"].call_args.kwargs["json"]["puppy_id"] == "puppy_001"
    api["profile"] = ("personal_puppy", "Maple")
    api["records"] = []
    at.run()
    assert any(b.label == "Add first check-in" for b in at.button)
    assert "Mochi" not in widget(at.text_area, "Ask PawGuide").proto.placeholder
