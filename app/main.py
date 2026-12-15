"""Streamlit interface for check-ins, image results, and document retrieval.

All persistent reads and writes go through the backend API. Streamlit reruns
this script on interaction; forms and submit buttons gate the write requests.
The browser remembers personal journals. The shared Mochi journal is read-only.
"""
import base64
import logging
import os
from datetime import date, timedelta
from html import escape
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from puppy_profiles import DEMO_ID, selected_profile

logger = logging.getLogger(__name__)

# Compose supplies the backend's service name; localhost supports native runs.
API_URL = os.getenv(
    "PAWGUIDE_API_URL",
    "http://localhost:8000"
)

st.set_page_config(
    page_title="PawGuide",
    page_icon="🐾",
    layout="wide"
)


ASSETS = Path(__file__).with_name("assets")
st.html(ASSETS / "journal.css")


# Keep HTTP details in helpers so the tabs work with records and DataFrames.
def save_checkin(record, puppy_id):
    """Save a daily observation through the FastAPI backend."""

    payload = {
        "puppy_id": puppy_id,
        "observation_date": record["observation_date"],
        "age_weeks": record["age_weeks"],
        "weight_kg": record["weight_kg"],
        "appetite": record["appetite"],
        "activity": record["activity"],
        "stool_consistency": record["stool_consistency"],
        "notes": record["notes"]
    }

    response = requests.post(
        f"{API_URL}/records",
        json=payload,
        timeout=10
    )

    response.raise_for_status()
    return response.json()


def load_checkins(puppy_id):
    """Retrieve all check-ins for the selected puppy."""

    response = requests.get(
        f"{API_URL}/records/{puppy_id}",
        timeout=10
    )

    response.raise_for_status()

    records = response.json()["records"]
    return pd.DataFrame(records)


def get_health_records(puppy_id):
    """Show an API error and return an empty frame so other tabs still render."""

    try:
        return load_checkins(puppy_id)

    except (requests.RequestException, ValueError, KeyError) as exc:
        logger.warning("Unable to load health records: %s", type(exc).__name__)
        st.error("Unable to load health records. Please try again shortly.")
        unavailable = pd.DataFrame()
        unavailable.attrs["unavailable"] = True
        return unavailable


def stool_appearance(label):
    return {
        "Normal": "Formed",
        "SoftPoop": "Soft",
        "Diarrhoea": "Loose or watery",
        "LackOfWater": "Hard or dry",
        "Unknown": "Not sure",
    }.get(label, label or "Unavailable")


def show_photo_result(label):
    st.write(f"**Photo analysis:** {stool_appearance(label)}")
    st.caption("The model describes the appearance in the photo. A photo alone cannot establish a diagnosis.")


st.html('<div class="paw-brand"><span aria-hidden="true">✿</span>PawGuide</div>')
intro = st.empty()
profile = selected_profile()
if profile is None:
    sample_photo = base64.b64encode((ASSETS / "puppy-avatar.webp").read_bytes()).decode("ascii")
    intro.html(f'<section class="journal-cover"><div><h1>Your puppy’s care journal</h1>'
               '<p>Explore Mochi’s sample journal or start one for your own puppy.</p></div>'
               f'<img alt="Mochi" src="data:image/webp;base64,{sample_photo}"></section>')
    st.stop()

puppy_id, puppy_name = profile
is_demo = puppy_id == DEMO_ID
if st.session_state.get("active_journal") != puppy_id:
    st.session_state.pop("pending_checkin_delete", None)
    st.session_state["journal_navigation"] = "Journal"
    st.session_state["active_journal"] = puppy_id

avatar_url = f"{API_URL}/puppies/{puppy_id}/avatar"
if not is_demo:
    with st.popover("Puppy profile", icon=":material/manage_accounts:"):
        with st.form(f"avatar_{puppy_id}", clear_on_submit=True):
            uploaded_avatar = st.file_uploader(
                "Change profile photo", type=["jpg", "jpeg", "png", "webp"],
                max_upload_size=5, key=f"avatar_upload_{puppy_id}",
            )
            save_avatar = st.form_submit_button("Save photo")
        if save_avatar:
            if uploaded_avatar is None:
                st.info("Choose a photo first.")
            else:
                try:
                    saved_avatar = requests.put(
                        avatar_url,
                        files={"file": (uploaded_avatar.name, uploaded_avatar.getvalue(), uploaded_avatar.type)},
                        timeout=20,
                    )
                    saved_avatar.raise_for_status()
                    st.success("Profile photo saved.")
                except requests.RequestException as exc:
                    if exc.response is not None and exc.response.status_code in (413, 422):
                        st.error("Choose a readable JPG, PNG or WebP under 5 MiB and 25 megapixels.")
                    else:
                        st.error("Could not save the profile photo. Please try again.")

        with st.expander("Journal ID"):
            st.code(puppy_id, language=None)
            st.caption("Save this ID to reopen your journal in another browser.")

        try:
            response = requests.get(
                f"{API_URL}/health",
                timeout=3
            )
            response.raise_for_status()

        except requests.RequestException:
            st.error("Backend disconnected")


portrait_bytes = (ASSETS / "puppy-avatar.webp").read_bytes() if is_demo else None
try:
    saved_photo = requests.get(avatar_url, timeout=5)
    if saved_photo.status_code != 404:
        saved_photo.raise_for_status()
        portrait_bytes = saved_photo.content
except requests.RequestException:
    st.caption("Saved profile photo unavailable.")
if portrait_bytes:
    photo = base64.b64encode(portrait_bytes).decode("ascii")
    portrait = f'<img alt="Puppy profile photo" src="data:image/webp;base64,{photo}">'
else:
    portrait = f'<span class="journal-initial" aria-hidden="true">{escape(puppy_name[0].upper())}</span>'

records = get_health_records(puppy_id)
today = date.today()
if not records.empty:
    records = records.sort_values(["observation_date", "id"], ascending=False)
    if is_demo:
        today = date.fromisoformat(str(records.iloc[0]["observation_date"]))
week = [(today - timedelta(days=offset)).isoformat() for offset in range(6, -1, -1)]
selected_key = f"journal_day_{puppy_id}"
week_key = f"journal_week_{puppy_id}"
edit_key = f"journal_edit_{puppy_id}"
calendar_key = f"journal_calendar_{puppy_id}"
question_key = f"question_{puppy_id}"


def select_day(day):
    st.session_state[selected_key] = day
    st.session_state.pop(edit_key, None)
    st.session_state[calendar_key] = date.fromisoformat(day)
    st.session_state[week_key] = day if day in week else None
    st.session_state["journal_navigation"] = "Journal"


def select_week_day():
    select_day(st.session_state[week_key])


def select_calendar_day():
    day = st.session_state[calendar_key]
    if day is None:
        st.session_state[calendar_key] = date.fromisoformat(st.session_state.get(selected_key, week[-1]))
    else:
        select_day(day.isoformat())


def ask_about_trends():
    st.session_state[question_key] = f"What changes appear in {puppy_name}’s recent check-ins?"
    st.session_state["journal_navigation"] = "Ask PawGuide"


def daily_form(selected):
    saved_day = None
    form_area = st.empty()
    with form_area.form(f"checkin_{puppy_id}_{selected}", clear_on_submit=True):

        st.subheader(f"Check-in for {date.fromisoformat(selected):%b %d}")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Your observations")
            appetite = st.pills(
                "Appetite",
                ["Normal", "Reduced", "Increased"],
            ) or "Unknown"

            activity = st.pills(
                "Activity level",
                ["Normal", "Reduced", "Increased"],
            ) or "Unknown"

            stool_consistency = st.pills(
                "Stool consistency (owner observation)",
                ["Normal", "SoftPoop", "Diarrhoea", "LackOfWater"],
                format_func=stool_appearance,
            ) or "Unknown"

        with col2:
            st.subheader("Measurements")
            age_weeks = st.number_input(
                "Age (weeks)",
                min_value=1,
                max_value=104,
                value=12
            )

            weight_kg = st.number_input(
                "Weight (kg)",
                min_value=0.0,
                value=0.0,
                step=0.1
            )

            st.caption(
                "Leave weight at 0 if not measured today."
            )

        with st.expander("Add a note or photo"):
            notes = st.text_area("Additional observations", placeholder="Anything else you noticed today?")

            uploaded_image = st.file_uploader(
                "Upload stool photograph (optional)",
                type=["jpg", "jpeg", "png", "webp"], max_upload_size=10
            )

        submitted = st.form_submit_button(
            "Save Check-in",
            type="primary"
        )

        st.form_submit_button("Cancel", on_click=st.session_state.update, args=({edit_key: False},))

    if submitted:

        # Validate image size before saving anything
        if (
            uploaded_image is not None
            and uploaded_image.size > 10 * 1024 * 1024
        ):
            st.error("Image exceeds 10 MiB.")

        else:
            record = {
                "observation_date": selected,
                "age_weeks": int(age_weeks),
                "weight_kg": (
                    float(weight_kg)
                    if weight_kg > 0
                    else None
                ),
                "appetite": appetite,
                "activity": activity,
                "stool_consistency": stool_consistency,
                "notes": notes.strip()
            }

            # The backend-generated ID is needed for the separate image request.
            # A later upload failure must not discard the saved observation.
            try:
                saved = save_checkin(record, puppy_id) #backend returned json response
                record_id = saved["record_id"]
                saved_day = selected
                form_area.empty()

                st.success(
                    f"Health check-in saved! "
                    f"Record ID: {record_id}"
                )

            except requests.RequestException as exc:
                logger.warning("Failed to save check-in: %s", type(exc).__name__)
                st.error("Unable to confirm that your check-in was saved. Please check your history before retrying.")

            else:
                # This endpoint stores the image and its prediction together.
                if uploaded_image is not None:

                    try:
                        with st.spinner("Uploading stool photograph..."):
                            response = requests.post(
                                f"{API_URL}/records/{record_id}/image",
                                files={
                                    "file": (
                                        uploaded_image.name,
                                        uploaded_image.getvalue(),
                                        uploaded_image.type
                                    )
                                },
                                timeout=90
                            )

                            response.raise_for_status()
                            image_result = response.json()

                        st.success(
                            "Photograph saved and linked "
                            "to this health check-in."
                        )

                        analysis = image_result["analysis"]

                        # Use the service's response status, since deployments can
                        # use either a trained model or explicit placeholder mode.
                        if analysis.get("status") == "not_analyzed":
                            st.info(
                                analysis.get(
                                    "notice",
                                    "Image stored. No classification "
                                    "has been performed."
                                )
                            )

                        elif analysis.get("status") == "success":
                            with st.container(border=True):
                                st.write(f"**Your observation:** {stool_appearance(stool_consistency)}")
                                show_photo_result(analysis.get("predicted_label"))

                        else:
                            st.warning(
                                "Image saved, but an unexpected "
                                "analysis status was returned."
                            )

                    except requests.RequestException as exc:
                        logger.warning("Image request failed: %s", type(exc).__name__)
                        st.warning(
                            "The health check-in was saved, "
                            "but the image could not be attached. "
                            "Please check your history before retrying."
                        )

                    except (ValueError, KeyError, TypeError) as exc:
                        logger.warning("Invalid image response: %s", type(exc).__name__)
                        st.warning(
                            "The health check-in was saved, "
                            "but the image response could not "
                            "be interpreted. Please check your history."
                        )
    return saved_day


def close_delete_confirmation():
    st.session_state.pop("pending_checkin_delete", None)


@st.dialog("Delete check-in?", on_dismiss=close_delete_confirmation)
def confirm_delete(puppy_id, record_id, day):
    st.write(f"Delete the check-in from {date.fromisoformat(day):%b %d, %Y} "
             f"(Record #{record_id}) and any attached photo? This cannot be undone.")
    with st.container(horizontal=True):
        if st.button("Keep check-in"):
            close_delete_confirmation()
            st.rerun()
        confirmed = st.button("Delete permanently", type="primary")
    if confirmed:
        try:
            response = requests.delete(f"{API_URL}/puppies/{puppy_id}/records/{record_id}", timeout=15)
            if response.status_code != 404:
                response.raise_for_status()
        except requests.RequestException:
            st.error("Could not confirm deletion. Check your journal before retrying.")
        else:
            close_delete_confirmation()
            st.rerun()


def show_entries(entries):
    for position, (_, record) in enumerate(entries.iterrows()):

        observation_date = record["observation_date"]
        weight_label = f"{record.weight_kg:.1f} kg" if pd.notna(record.weight_kg) else "No weight"

        with st.expander(
            f"{observation_date} — "
            f"{weight_label} · {record.appetite} appetite "
            f"(Record #{record['id']})", expanded=(position == 0)
        ):

            # Age
            age = record["age_weeks"]

            if pd.notna(age):
                st.write(
                    f"**Age:** {int(age)} weeks"
                )
            else:
                st.write(
                    "**Age:** Not recorded"
                )

            # Weight
            weight = record["weight_kg"]

            if pd.notna(weight):
                st.write(
                    f"**Weight:** {float(weight):.2f} kg"
                )
            else:
                st.write(
                    "**Weight:** Not recorded"
                )

            # Appetite and activity
            st.write(
                f"**Appetite:** {record['appetite']}"
            )

            st.write(
                f"**Activity:** {record['activity']}"
            )

            st.write(
                f"**Stool consistency:** "
                f"{stool_appearance(record['stool_consistency'])}"
            )

            # Notes
            notes = record["notes"]

            if pd.notna(notes) and str(notes).strip():
                st.write(
                    f"**Additional notes:** {notes}"
                )
            else:
                st.write(
                    "**Additional notes:** None"
                )

            # Linked stool photograph and vision result
            if record.get("has_image"):

                st.divider()
                photo_panel = st.expander(
                    "View stool photo", expanded=False, on_change="rerun",
                    key=f"record_photo_{puppy_id}_{record['id']}",
                )
                if photo_panel.open:
                    with photo_panel:
                        image_url = (
                            f"{API_URL}/records/"
                            f"{int(record['id'])}/image"
                        )

                        # Fetch bytes from the backend server-side: its Compose
                        # hostname is not necessarily reachable in the user's browser.
                        try:
                            image_response = requests.get(
                                image_url,
                                timeout=15
                            )

                            image_response.raise_for_status()

                            st.image(
                                image_response.content,
                                caption="Saved stool photograph",
                                width=300
                            )

                        except requests.RequestException:
                            st.warning(
                                "The saved photograph could not be loaded."
                            )

                st.subheader("Vision Analysis")

                status = record.get("analysis_status")

                if status == "not_analyzed":
                    st.info(
                        record.get("image_notice")
                        or (
                            "The photograph was saved, "
                            "but no classification was performed."
                            )
                        )

                elif status == "success":

                    show_photo_result(record.get("predicted_label"))

                else:
                    st.warning(
                        "Analysis status is unavailable."
                    )

            else:
                st.caption(
                    "No stool photograph attached "
                    "to this check-in."
                )

            if is_demo:
                continue
            target = (puppy_id, int(record["id"]))
            if st.button("Delete check-in", key=f"delete_{puppy_id}_{record['id']}", icon=":material/delete:"):
                st.session_state["pending_checkin_delete"] = target
            if st.session_state.get("pending_checkin_delete") == target:
                confirm_delete(*target, observation_date)


def browse_history(records, location):
    if records.empty:
        st.caption("No previous check-ins found.")
        return
    days = records.drop_duplicates("observation_date")
    months = days["observation_date"].str[:7]
    for month, group in days.groupby(months, sort=False):
        with st.expander(date.fromisoformat(month + "-01").strftime("%B %Y"),
                         expanded=month == months.iloc[0]):
            for row in group.itertuples():
                day = row.observation_date
                label = f"{date.fromisoformat(day):%b %d} · {row.appetite} appetite"
                st.button(label, key=f"{location}_{puppy_id}_{day}", width="stretch",
                          on_click=select_day, args=(day,))


selected = st.session_state.get(selected_key, week[-1])
cover = st.empty()
history_menu = st.container(key="mobile_history")
journal, ask_page = st.tabs(["Journal", "Ask PawGuide"], key="journal_navigation", on_change="rerun")
with journal:
    week_panel = st.container(key="week_panel")
    with st.container(key="day_actions", horizontal=True, vertical_alignment="center"):
        day_heading = st.empty()
        add_action = st.empty()
    entries = records if records.empty else records[records["observation_date"] == selected]
    show_form = not is_demo and st.session_state.get(edit_key, False)
    saved_day = daily_form(selected) if show_form else None
    if saved_day:
        selected = saved_day
        st.session_state[selected_key] = saved_day
        st.session_state[week_key] = saved_day if saved_day in week else None
        st.session_state[edit_key] = False
        records = get_health_records(puppy_id)
        if not records.empty:
            records = records.sort_values(["observation_date", "id"], ascending=False)
        entries = records if records.empty else records[records["observation_date"] == selected]

    day_heading.header(f"Journal · {date.fromisoformat(selected):%B %d, %Y}")
    with st.container():
        if not entries.empty:
            show_entries(entries)
        elif not records.attrs.get("unavailable"):
            st.caption(f"{date.fromisoformat(selected):%b %d} · No check-ins recorded.")
    if not is_demo and (not show_form or saved_day):
        label = "Add another check-in" if not entries.empty else f"Add check-in for {date.fromisoformat(selected):%b %d}"
        if records.empty and not records.attrs.get("unavailable") and selected == week[-1]:
            label = "Add first check-in"
        add_action.button(label, type="primary", on_click=st.session_state.update, args=({edit_key: True},))
    with week_panel:
        logged = set(records["observation_date"]) if not records.empty else set()
        if week_key not in st.session_state:
            st.session_state[week_key] = selected if selected in week else None
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown("**Check-in days**")
            with st.popover("Choose date", icon=":material/calendar_month:"):
                if calendar_key not in st.session_state:
                    st.session_state[calendar_key] = date.fromisoformat(selected)
                st.date_input("Journal date", key=calendar_key, on_change=select_calendar_day,
                              min_value=date(1900, 1, 1), max_value=max(today, date.fromisoformat(selected)))
        st.radio("Check-in days", week, index=None, horizontal=True, key=week_key,
                 width="stretch", label_visibility="collapsed", on_change=select_week_day,
                 format_func=lambda day: f"{date.fromisoformat(day):%a} **{date.fromisoformat(day).day}**"
                 + (" :green[●]" if day in logged else ""))
        st.caption("● Recorded")
    st.divider()
    st.header("Recent trends")
    st.caption("Last 30 days · across all check-ins")
    start_day = (today - timedelta(days=29)).isoformat()
    df = records if records.empty else records[records.observation_date.between(start_day, week[-1])]
    if df.empty:
        st.info("No check-ins in the last 30 days.")
    else:

        # Summary metrics
        col1, col2, col3 = st.columns(3)

        latest = df.iloc[0]
        col1.metric("Latest check-in", latest["observation_date"], border=True)
        weight = latest["weight_kg"]
        col2.metric("Weight at check-in", f"{weight:.1f} kg" if pd.notna(weight) else "Not recorded", border=True)
        col3.metric("Latest Appetite", latest["appetite"], border=True)

        st.divider()

        # Missing weights remain absent rather than becoming zero-weight samples.
        st.subheader("Weight History")

        weight_df = df.dropna(
            subset=["weight_kg"]
        ).copy()

        if not weight_df.empty:

            # A day is represented by its last recorded non-missing weight.
            daily = weight_df.sort_values("id").drop_duplicates("observation_date", keep="last")
            daily = daily.sort_values("observation_date")
            if len(daily) == 1:
                row = daily.iloc[0]
                st.write(f"{row.weight_kg:.2f} kg on {date.fromisoformat(row.observation_date):%b %d, %Y}")
                st.caption("Record weight on another day to see a trend.")
            else:
                days = daily["observation_date"].tolist()
                tick_days = [days[round(i * (len(days) - 1) / (min(len(days), 5) - 1))]
                             for i in range(min(len(days), 5))]
                st.vega_lite_chart(
                    daily[["observation_date", "weight_kg"]],
                    {
                        "mark": {"type": "line", "point": True},
                        "encoding": {
                            "x": {"field": "observation_date", "type": "temporal", "title": "Date",
                                  "scale": {"type": "utc"}, "axis": {"values": tick_days, "format": "%b %d"}},
                            "y": {"field": "weight_kg", "type": "quantitative", "title": "Weight (kg)"},
                            "tooltip": [
                                {"field": "observation_date", "type": "nominal", "title": "Date"},
                                {"field": "weight_kg", "type": "quantitative", "title": "Weight (kg)"},
                            ],
                        },
                    }, width="stretch",
                )
                st.caption("Last recorded weight for each day.")

        else:

            st.info(
                "No weight measurements have been recorded."
            )

        st.divider()

        # Recent observations
        st.subheader("Recent Health Observations")

        display_columns = [
            "observation_date",
            "weight_kg",
            "appetite",
            "activity",
            "stool_consistency"
        ]

        st.dataframe(
            df[display_columns],
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "These visualizations summarize recorded "
            "observations and do not provide a diagnosis."
        )
        st.button("Ask about these changes", on_click=ask_about_trends)


if records.attrs.get("unavailable"):
    journal_status = "Recent check-ins are unavailable."
elif records.empty:
    journal_status = "Ready for a first check-in."
else:
    last_day = date.fromisoformat(str(records["observation_date"].max()))
    journal_status = ("Today’s check-in is saved." if last_day == today else
                      f"Last check-in · {last_day:%b %d, %Y}")
if is_demo:
    journal_status = "Read-only sample · " + (f"Check-ins through {today:%b %d, %Y}" if not records.empty else journal_status)
with cover:
    st.html(f"""
      <section class="journal-cover">
        <div><time datetime="{today.isoformat()}">{today:%A, %B %d}</time>
        <h1>{escape(puppy_name)}’s care journal</h1><p>{journal_status}</p></div>
        {portrait}
      </section>
    """)
# Keep history in the same position across both pages.
with st.sidebar:
    st.header("History")
    browse_history(records, "sidebar")
with history_menu, st.popover("Browse history", icon=":material/calendar_month:"):
    browse_history(records, "mobile")

# Tab 4: Generate an LLM answer grounded in retrieved veterinary passages.
with ask_page:
    st.header("Ask PawGuide")

    st.write(
        "Ask a question about your puppy's health and get "
        "an answer informed by this puppy’s recent check-ins, image classification "
        "results, and veterinary documents. Original photos are not sent to the assistant."
    )

    question = st.text_area(
        "Ask PawGuide",
        key=question_key,
        placeholder=(
            "What stool consistency did I record for Mochi on December 8? "
            "Separately, what are two common causes of diarrhea in dogs according to the veterinary handbook? "
            "Please cite Mochi’s check-ins for the first answer and the handbook for the second."
            if is_demo else "According to the veterinary handbook, what are two common causes of diarrhea in dogs?"
        ),
        height=200
    )

    if st.button("Ask PawGuide", type="primary"):

        if not question.strip():
            st.warning("Please enter a question.")

        else:
            with st.spinner("Retrieving sources and generating an answer..."):

                try:
                    response = requests.post(
                        f"{API_URL}/ask",
                        json={
                            "question": question.strip(),
                            "top_k": 3,
                            "puppy_id": puppy_id,
                        },
                        timeout=120
                    )

                    response.raise_for_status()
                    result = response.json()

                    answer = result["answer"]
                    passages = result["passages"]

                    # Display Gemini-generated answer
                    st.subheader("PawGuide's Answer")
                    fallback = result.get("answer_mode") == "record_summary_fallback"
                    if fallback:
                        st.caption(f"I could summarize {puppy_name}’s check-ins, but could not verify a veterinary answer to your question.")
                        with st.expander("Read the saved-record summary"):
                            st.markdown(answer)
                    else:
                        st.markdown(answer)

                    # Display retrieved passages as supporting sources
                    st.subheader("Sources")

                    if not passages:
                        st.info("No supporting veterinary passages were found.")

                    else:
                        st.caption(
                            "Passages retrieved for this question." if fallback else
                            "Numbered citations in the answer correspond to "
                            "the retrieved veterinary passages below."
                        )

                        for index, passage in enumerate(passages, start=1):
                            source = passage.get("source", "Unknown source")
                            page = passage.get("page", "Unknown")

                            with st.expander(
                                f"[{index}] {source} (Page {page})",
                                expanded=False
                            ):
                                st.write(passage.get("text", ""))

                    health_context = result.get("health_context")
                    if health_context is not None:
                        st.caption(
                            f"Puppy: {health_context['puppy_id']} · "
                            f"{health_context['window_start']} to {health_context['window_end']} · "
                            f"{health_context['record_count']} check-ins supplied"
                        )
                        if not health_context["records"]:
                            st.info("No recent check-ins found for this puppy. This answer uses veterinary references only.")
                        else:
                            count = len(health_context["records"])
                            with st.expander(f"View {count} check-in{'s' if count != 1 else ''}"):
                                changes = health_context.get("observed_changes", {})

                                if changes:
                                    st.subheader("Recorded Health Changes")
                                    st.caption(
                                        "Calculated across all supplied check-ins, not just the latest three, "
                                        "not generated by the LLM."
                                    )

                                    weight = changes.get("weight", {})
                                    col1, col2 = st.columns(2)

                                    delta = weight.get("delta_kg")
                                    if delta is not None and weight.get("pattern") != "same_day_only":
                                        col1.metric("Weight change", f"{delta} kg")
                                        col1.caption(
                                            f"{weight['first']['value']} to "
                                            f"{weight['last']['value']} kg"
                                        )
                                    else:
                                        col1.metric("Weight change", "Unavailable")
                                        col1.caption("Insufficient observations across dates.")

                                    col2.metric(
                                        "Recorded days",
                                        changes.get("distinct_recorded_days", 0),
                                    )

                                    for field in ("appetite", "activity"):
                                        category = changes.get("categories", {}).get(field, {})
                                        observations = category.get("observations", [])
                                        if observations:
                                            sequence = " → ".join(
                                                item["value"] for item in observations
                                            )
                                            st.write(f"**{field.capitalize()}:** {sequence}")
                                            st.caption(
                                                category.get("pattern", "").replace("_", " ")
                                            )

                                    st.caption(
                                        "These comparisons describe recorded observations "
                                        "only and do not establish clinical improvement "
                                        "or deterioration."
                                    )

                                st.caption("Owner observations and Vision model predictions; not diagnoses. [Record ID] refers to the records below.")
                                if health_context["has_more_records"]:
                                    st.info("Only the latest 14 check-ins in this 30-day window were supplied.")
                                for record in health_context["records"]:
                                    st.write(f"Record {record['id']} — {record['observation_date']}")
                                    if record.get("weight_kg") is not None:
                                        st.write(f"**Weight:** {record['weight_kg']} kg")
                                    if record.get("age_weeks") is not None:
                                        st.write(f"**Age:** {record['age_weeks']} weeks")
                                    for field, title in (("appetite", "Appetite"), ("activity", "Activity"),
                                                         ("stool_consistency", "Stool appearance"), ("notes", "Notes")):
                                        if record.get(field):
                                            value = stool_appearance(record[field]) if field == "stool_consistency" else record[field]
                                            st.write(f"**{title}:** {value}")
                                    label = (record.get("image_analysis") or {}).get("predicted_label")
                                    if label:
                                        show_photo_result(label)

                except requests.RequestException as exc:
                    logger.warning("Answer request failed: %s", type(exc).__name__)
                    st.error("PawGuide is temporarily unable to answer your question. Please try again shortly.")

                except (ValueError, KeyError, TypeError) as exc:
                    logger.warning("Unexpected backend response: %s", type(exc).__name__)
                    st.error("PawGuide received an unexpected response. Please try again shortly.")

    st.divider()

    st.caption(
        "PawGuide provides educational information "
        "and does not replace professional veterinary care."
    )
