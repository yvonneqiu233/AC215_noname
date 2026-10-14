
from pathlib import Path
from datetime import date
import sqlite3
import uuid

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "runtime"
IMAGE_DIR = DATA_DIR / "images"
DB_PATH = DATA_DIR / "pawguide.db"

DATA_DIR.mkdir(exist_ok=True)
IMAGE_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="PawGuide",
    page_icon="🐾",
    layout="wide"
)


# user database
def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS checkins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                puppy_name TEXT NOT NULL,
                observation_date TEXT NOT NULL,
                age_weeks INTEGER,
                weight_kg REAL,
                appetite TEXT,
                activity TEXT,
                stool_consistency TEXT,
                notes TEXT,
                image_path TEXT
            )
        """)


def save_checkin(record):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO checkins (
                puppy_name, observation_date, age_weeks,
                weight_kg, appetite, activity,
                stool_consistency, notes, image_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            record["puppy_name"],
            record["observation_date"],
            record["age_weeks"],
            record["weight_kg"],
            record["appetite"],
            record["activity"],
            record["stool_consistency"],
            record["notes"],
            record["image_path"]
        ))


def load_checkins():
    with get_connection() as conn:
        return pd.read_sql_query(
            "SELECT * FROM checkins ORDER BY observation_date DESC, id DESC",
            conn
        )


initialize_database()

# side bar
with st.sidebar:
    st.title("🐾 PawGuide")
    st.caption("Your puppy's health companion")
    st.divider()
 

# main page
st.title("🐾 PawGuide")
st.write(
    "Track your puppy's daily health and explore "
    "evidence-based veterinary information."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "📝 Daily Check-in",
    "📊 Health Overview",
    "📅 Health History",
    "💬 PawGuide Assistant"
])

# page 1: daily checkin
with tab1:
    st.header("Daily Health Check-in")
    st.write("Record your puppy's health observations.")

    with st.form("daily_checkin", clear_on_submit=True):
        col1, col2 = st.columns(2)

        with col1:
            puppy_name = st.text_input("Puppy name")
            observation_date = st.date_input(
                "Observation date", value=date.today()
            )
            age_weeks = st.number_input(
                "Age (weeks)", min_value=1, max_value=104, value=12
            )
            weight_kg = st.number_input(
                "Weight (kg)", min_value=0.0, value=0.0, step=0.1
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

        uploaded_image = st.file_uploader(
            "Upload stool photograph (optional)",
            type=["jpg", "jpeg", "png"]
        )

        submitted = st.form_submit_button(
            "Save Check-in", type="primary"
        )

    if submitted:
        if not puppy_name.strip():
            st.error("Please enter your puppy's name.")
        elif uploaded_image and uploaded_image.size > 10 * 1024 * 1024:
            st.error("Please upload an image smaller than 10 MB.")
        else:
            image_path = None

            if uploaded_image is not None:
                suffix = Path(uploaded_image.name).suffix.lower()
                image_filename = f"{uuid.uuid4().hex}{suffix}"
                destination = IMAGE_DIR / image_filename
                destination.write_bytes(uploaded_image.getvalue())
                image_path = str(destination)

            record = {
                "puppy_name": puppy_name.strip(),
                "observation_date": observation_date.isoformat(),
                "age_weeks": age_weeks,
                "weight_kg": weight_kg if weight_kg > 0 else None,
                "appetite": appetite,
                "activity": activity,
                "stool_consistency": stool_consistency,
                "notes": notes,
                "image_path": image_path
            }

            save_checkin(record)
            st.success("Daily check-in saved successfully!")

# page 2: health overview
with tab2:
    st.header("Health Overview")

    df = load_checkins()

    if df.empty:
        st.info("Add your first daily check-in to see health trends.")
    else:
        puppies = sorted(df["puppy_name"].unique())
        selected_puppy = st.selectbox(
            "Select puppy", puppies, key="overview_puppy"
        )

        puppy_df = df[
            df["puppy_name"] == selected_puppy
        ].copy()

        col1, col2, col3 = st.columns(3)
        col1.metric("Check-ins", len(puppy_df))
        col2.metric(
            "Latest appetite",
            puppy_df.iloc[0]["appetite"]
        )
        col3.metric(
            "Latest activity",
            puppy_df.iloc[0]["activity"]
        )

        st.subheader("Weight History")
        weight_df = puppy_df.dropna(subset=["weight_kg"]).copy()

        if not weight_df.empty:
            weight_df["observation_date"] = pd.to_datetime(
                weight_df["observation_date"]
            )
            weight_df = weight_df.sort_values("observation_date")

            st.line_chart(
                weight_df,
                x="observation_date",
                y="weight_kg"
            )
        else:
            st.info("No weight measurements recorded yet.")

        st.subheader("Recent Observations")
        st.dataframe(
            puppy_df[
                ["observation_date", "appetite",
                 "activity", "stool_consistency"]
            ],
            hide_index=True
        )

# page 3: health history
with tab3:
    st.header("Health History")

    df = load_checkins()

    if df.empty:
        st.info("No health records available.")
    else:
        puppies = sorted(df["puppy_name"].unique())
        selected_puppy = st.selectbox(
            "Select puppy", puppies, key="history_puppy"
        )

        puppy_df = df[df["puppy_name"] == selected_puppy]

        for _, record in puppy_df.iterrows():
            with st.expander(
                f"{record['observation_date']} — "
                f"{record['stool_consistency']}"
            ):
                st.write(f"Weight: {record['weight_kg']} kg")
                st.write(f"Appetite: {record['appetite']}")
                st.write(f"Activity: {record['activity']}")
                st.write(f"Notes: {record['notes']}")

                image_path = record["image_path"]
                if image_path and Path(image_path).is_file():
                    st.image(image_path, width=300)

# page 4: llm assistant
with tab4:
    st.header("PawGuide Assistant")

    st.write(
        "Ask a question about your puppy's health. "
        "Veterinary knowledge retrieval will be connected "
        "to the RAG service."
    )

    question = st.text_area(
        "Your question",
        placeholder="My puppy has loose stool. What should I monitor?"
    )

    if st.button("Ask PawGuide"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            st.info(
                "RAG integration is not connected yet. "
                "Your question was received, but no "
                "AI-generated response is available."
            )
            st.write("Question submitted:", question)

st.divider()
st.caption(
    "PawGuide provides educational support and "
    "does not diagnose diseases or replace a veterinarian."
)
