"""The shared Mochi journal can be viewed by every visitor."""
from fastapi import HTTPException

DEMO_PUPPY_ID = "puppy_001"


def require_writable_journal(puppy_id: str) -> None:
    if puppy_id == DEMO_PUPPY_ID:
        raise HTTPException(403, "Mochi’s sample journal is read-only.")
