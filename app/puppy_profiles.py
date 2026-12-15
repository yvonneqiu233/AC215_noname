"""Read the active local journal from the browser's journal picker."""
from pathlib import Path
import re

import streamlit as st

ASSETS = Path(__file__).with_name("assets")
DEMO_ID = "puppy_001"

_picker = st.components.v2.component(
    "journal_picker", html=(ASSETS / "profiles.html").read_text(),
    js=(ASSETS / "profiles.js").read_text(), css=(ASSETS / "profiles.css").read_text(),
)


def selected_profile():
    result = _picker(key="journal_picker", data={"demo": DEMO_ID}, on_profile_change=lambda: None)
    profile = result.profile
    if not isinstance(profile, dict):
        return None
    puppy_id = profile.get("id", "")
    name = profile.get("name", "")
    if not isinstance(puppy_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", puppy_id):
        return None
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 60:
        return None
    return puppy_id, "Mochi" if puppy_id == DEMO_ID else name.strip()
