"""Streamlit interface for check-ins, image results, and document retrieval.

All persistent reads and writes go through the backend API. Streamlit reruns
this script on interaction; forms and submit buttons gate the write requests.
The MS2 interface uses one fixed puppy profile rather than user accounts.
"""
from datetime import date
import os

import pandas as pd
import requests
import streamlit as st

# Compose supplies the backend's service name; localhost supports native runs.
API_URL = os.getenv(
    "PAWGUIDE_API_URL",
    "http://localhost:8000"
)

# Temporary single-puppy profile for MS2 demonstration
DEMO_PUPPY_ID = "puppy_001"
DEMO_PUPPY_NAME = "Mochi"

st.set_page_config(
    page_title="PawGuide",
    page_icon="🐾",
    layout="wide"
)


# Keep HTTP details in helpers so the tabs work with records and DataFrames.
def save_checkin(record):
    """Save a daily observation through the FastAPI backend."""

    payload = {
        "puppy_id": DEMO_PUPPY_ID,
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


def load_checkins():
    """Retrieve all check-ins for the demo puppy."""

    response = requests.get(
        f"{API_URL}/records/{DEMO_PUPPY_ID}",
        timeout=10
    )

    response.raise_for_status()

    records = response.json()["records"]
    return pd.DataFrame(records)


def get_health_records():
    """Show an API error and return an empty frame so other tabs still render."""

    try:
        return load_checkins()

    except (requests.RequestException, ValueError, KeyError) as exc:
        st.error(f"Unable to load health records: {exc}")
        return pd.DataFrame()


# Sidebar: this health request checks backend reachability, not every dependency.
with st.sidebar:

    st.title("🐾 PawGuide")
    st.caption("Your puppy's health companion")

    st.divider()

    st.subheader("Puppy Profile")
    st.write(f"**Name:** {DEMO_PUPPY_NAME}")
    st.write(f"**ID:** {DEMO_PUPPY_ID}")

    st.caption("Single-puppy demonstration for MS2")

    st.divider()

    st.subheader("System Status")

    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=3
        )
        response.raise_for_status()
        st.success("Backend connected")

    except requests.RequestException:
        st.error("Backend disconnected")

    st.divider()

    st.caption(
        "PawGuide is an educational health-monitoring "
        "prototype and does not replace veterinary care."
    )


# main page
st.title("🐾 PawGuide")

st.write(
    "Track your puppy's daily health, review previous "
    "observations, and explore evidence-based "
    "veterinary information."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "📝 Daily Check-in",
    "📊 Health Overview",
    "📅 Health History",
    "💬 PawGuide Assistant"
])


# Tab 1: save the observation first, then optionally attach its photograph.
with tab1:
    st.header("Daily Health Check-in")

    st.write(
        "Record your puppy's health observations "
        "and optionally attach a stool photograph."
    )

    with st.form("daily_checkin", clear_on_submit=True):

        col1, col2 = st.columns(2)

        with col1:
            st.text_input(
                "Puppy name",
                value=DEMO_PUPPY_NAME,
                disabled=True
            )

            observation_date = st.date_input(
                "Observation date",
                value=date.today()
            )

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

        with col2:
            appetite = st.selectbox(
                "Appetite",
                ["Unknown", "Normal", "Reduced", "Increased"]
            )

            activity = st.selectbox(
                "Activity level",
                ["Unknown", "Normal", "Reduced", "Increased"]
            )

            stool_consistency = st.selectbox(
                "Stool consistency (owner observation)",
                ["Unknown", "Formed", "Soft", "Loose", "Watery"]
            )

        notes = st.text_area("Additional observations")

        st.subheader("Stool Photograph")

        uploaded_image = st.file_uploader(
            "Upload stool photograph (optional)",
            type=["jpg", "jpeg", "png", "webp"]
        )

        st.caption(
            "The photograph will be linked to this check-in. "
            "The vision model currently runs in placeholder mode "
            "and will not generate a classification."
        )

        submitted = st.form_submit_button(
            "Save Check-in",
            type="primary"
        )

    if submitted:

        # Validate image size before saving anything
        if (
            uploaded_image is not None
            and uploaded_image.size > 10 * 1024 * 1024
        ):
            st.error("Image exceeds 10 MiB.")

        else:
            record = {
                "observation_date": observation_date.isoformat(),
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
                saved = save_checkin(record) #backend returned json response
                record_id = saved["record_id"]

                st.success(
                    f"Health check-in saved! "
                    f"Record ID: {record_id}"
                )

            except requests.RequestException as exc:
                st.error(f"Failed to save check-in: {exc}")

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
                            st.write(
                                "**Predicted stool class:**",
                                analysis.get("predicted_label")
                            )

                            st.write(
                                "**Class probabilities:**",
                                analysis.get(
                                    "class_probabilities", {}
                                )
                            )

                        else:
                            st.warning(
                                "Image saved, but an unexpected "
                                "analysis status was returned."
                            )

                    except requests.RequestException as exc:
                        st.warning(
                            "The health check-in was saved, "
                            "but the image could not be attached. "
                            f"Details: {exc}"
                        )

                    except (ValueError, KeyError, TypeError) as exc:
                        st.warning(
                            "The health check-in was saved, "
                            "but the image response could not "
                            f"be interpreted: {exc}"
                        )



# tab2: health overview
with tab2:

    st.header("Health Overview")

    st.caption(
        f"Displaying health observations for "
        f"{DEMO_PUPPY_NAME} ({DEMO_PUPPY_ID})"
    )

    df = get_health_records()

    if df.empty:

        st.info(
            "No health records available. "
            "Create a check-in to see health trends."
        )

    else:

        # Sort newest first
        df = df.sort_values(
            by=["observation_date", "id"],
            ascending=[False, False]
        )

        # Summary metrics
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Check-ins",
            len(df)
        )

        col2.metric(
            "Latest Appetite",
            df.iloc[0]["appetite"]
        )

        col3.metric(
            "Latest Activity",
            df.iloc[0]["activity"]
        )

        st.divider()

        # Missing weights remain absent rather than becoming zero-weight samples.
        st.subheader("Weight History")

        weight_df = df.dropna(
            subset=["weight_kg"]
        ).copy()

        if not weight_df.empty:

            weight_df["observation_date"] = pd.to_datetime(
                weight_df["observation_date"]
            )

            weight_df = weight_df.sort_values(
                "observation_date"
            )

            st.line_chart(
                weight_df,
                x="observation_date",
                y="weight_kg",
                x_label="Observation Date",
                y_label="Weight (kg)"
            )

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


# tab3: health history
with tab3:

    st.header("Health History")

    st.caption(
        f"Past check-ins for {DEMO_PUPPY_NAME}"
    )

    df = get_health_records()

    if df.empty:

        st.info(
            "No previous check-ins found."
        )

    else:

        df = df.sort_values(
            by=["observation_date", "id"],
            ascending=[False, False]
        )

        for _, record in df.iterrows():

            observation_date = record["observation_date"]
            stool = record["stool_consistency"]

            with st.expander(
                f"{observation_date} — "
                f"Stool: {stool} "
                f"(Record #{record['id']})"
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
                    f"{record['stool_consistency']}"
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
                    st.subheader("Stool Photograph")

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

                        st.write(
                            "**Predicted stool class:**",
                            record.get("predicted_label")
                        )

                        st.write(
                            "**Class probabilities:**"
                        )

                        st.json(
                            record.get("class_probabilities") or {}
                        )

                    else:
                        st.warning(
                            "Analysis status is unavailable."
                        )

                    st.caption(
                        f"Model mode: "
                        f"{record.get('model_mode') or 'unknown'}"
                    )

                else:
                    st.caption(
                        "No stool photograph attached "
                        "to this check-in."
                    )



# Tab 4: show retrieved PDF passages with citations; this flow has no LLM
# generation step and does not synthesize an answer from those passages.
with tab4:
    st.header("PawGuide Assistant")

    st.write(
        "Ask a question about your puppy's health and "
        "retrieve relevant information from veterinary documents."
    )

    question = st.text_area(
        "Ask PawGuide",
        placeholder="What should I monitor if my puppy has diarrhea?",
        height=120
    )

    if st.button("Ask PawGuide", type="primary"):

        if not question.strip():
            st.warning("Please enter a question.")

        else:
            with st.spinner("Searching veterinary documents..."):

                try:
                    response = requests.post(
                        f"{API_URL}/ask",
                        json={
                            "question": question.strip(),
                            "top_k": 3
                        },
                        timeout=90
                    )

                    response.raise_for_status()
                    result = response.json()

                    passages = result["passages"]

                    if not passages:
                        st.info(
                            "No relevant veterinary passages were found."
                        )

                    else:
                        st.subheader("Retrieved Veterinary Information")

                        st.caption(
                            "The following are retrieved excerpts "
                            "from veterinary documents, not "
                            "an AI-generated medical answer."
                        )

                        for index, passage in enumerate(
                            passages, start=1
                        ):
                            source = passage.get(
                                "source", "Unknown source"
                            )
                            page = passage.get("page", "Unknown")

                            with st.expander(
                                f"Source {index}: {source} "
                                f"(Page {page})",
                                expanded=(index == 1)
                            ):
                                st.write(
                                    passage.get("text", "")
                                )

                except requests.RequestException as exc:
                    st.error(
                        f"Unable to retrieve veterinary information: {exc}"
                    )

                except (ValueError, KeyError, TypeError) as exc:
                    st.error(
                        f"Unexpected backend response: {exc}"
                    )

    st.divider()

    st.caption(
        "PawGuide provides educational information "
        "and does not replace professional veterinary care."
    )



# footnote
st.divider()

st.caption(
    "PawGuide is an educational puppy health-monitoring "
    "prototype. It does not diagnose conditions or "
    "replace professional veterinary care."
)
