
"""Generate source-grounded evaluation questions using Gemini on Vertex AI."""

import argparse
import json
import os
import random
import time
from pathlib import Path

from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError


ROOT = Path(__file__).resolve().parents[1]
METADATA_FILE = ROOT / "data/processed/embedding_metadata.json"
OUTPUT_FILE = ROOT / "evaluation/questions.json"

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-4-argon")


def save_progress(questions, seed):
    """Save completed questions after every successful generation."""
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "seed": seed,
        "model": MODEL_NAME,
        "questions": questions,
    }

    temp_file = OUTPUT_FILE.with_suffix(".tmp")
    temp_file.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temp_file.replace(OUTPUT_FILE)


def generate_question(client, passage, max_retries=5):
    """Generate one question with exponential backoff for transient errors."""

    prompt = f"""
You are generating a retrieval evaluation dataset for PawGuide,
an educational dog health assistant.

Using ONLY the reference passage below, write ONE realistic
question a dog owner might ask.

Requirements:
- The question must be answerable from the passage.
- Focus on dog health, symptoms, nutrition, or care.
- Do not introduce medical claims absent from the passage.
- Do not mention the passage or its source.
- Return ONLY the question, without explanation.

Reference passage:
{passage}
"""

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    max_output_tokens=150,
                ),
            )

            question = (response.text or "").strip()

            if not question:
                raise ValueError("Gemini returned an empty question.")

            return question

        except (ClientError, ServerError) as e:
            code = getattr(e, "code", None)

            if code not in (429, 500, 503):
                raise

            if attempt == max_retries - 1:
                raise

            wait = min(120, 10 * (2 ** attempt))
            print(
                f"API error {code}. "
                f"Retrying in {wait} seconds..."
            )
            time.sleep(wait)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delay", type=float, default=5)
    args = parser.parse_args()

    if args.n < 1:
        raise ValueError("--n must be at least 1.")

    metadata = json.loads(
        METADATA_FILE.read_text(encoding="utf-8")
    )

    chunks = metadata["chunks"]

    candidates = [
        chunk
        for chunk in chunks
        if len(chunk["text"].strip()) >= 300
    ]

    if args.n > len(candidates):
        raise ValueError("Not enough eligible chunks.")

    rng = random.Random(args.seed)
    selected = rng.sample(candidates, args.n)

    # Resume previous generation when configuration matches.
    questions = []

    if OUTPUT_FILE.exists():
        previous = json.loads(
            OUTPUT_FILE.read_text(encoding="utf-8")
        )

        if (
            previous.get("seed") == args.seed
            and previous.get("model") == MODEL_NAME
        ):
            selected_ids = {
                chunk["chunk_id"] for chunk in selected
            }

            questions = [
                question
                for question in previous.get("questions", [])
                if question["source_chunk_id"] in selected_ids
            ]

            print(
                f"Found {len(questions)} previously "
                f"generated questions."
            )
        else:
            raise ValueError(
                "Existing questions.json uses a different seed "
                "or model. Rename or remove it before starting "
                "a new evaluation dataset."
            )

    completed_ids = {
        question["source_chunk_id"]
        for question in questions
    }

    client = genai.Client(
        vertexai=True,
        project=os.environ["GCP_PROJECT"],
        location=os.getenv("GCP_LOCATION", "global"),
    )

    for i, chunk in enumerate(selected, start=1):

        chunk_id = chunk["chunk_id"]

        if chunk_id in completed_ids:
            print(f"[{i}/{args.n}] Already completed. Skipping.")
            continue

        print(f"[{i}/{args.n}] Generating...", flush=True)

        try:
            question = generate_question(
                client,
                chunk["text"],
            )

        except (ClientError, ServerError) as e:
            print(f"Stopping after API error: {e}")
            print("Completed questions have been saved.")
            break

        except ValueError as e:
            print(f"Skipping chunk {chunk_id}: {e}")
            continue

        record = {
            "question_id": f"q{i:03d}",
            "question": question,
            "source_chunk_id": chunk_id,
            "source": chunk["source"],
            "page": chunk["page"],
        }

        questions.append(record)
        completed_ids.add(chunk_id)

        save_progress(questions, args.seed)

        print(f"[{i}/{args.n}] {question}", flush=True)

        time.sleep(args.delay)

    # Keep output in deterministic sample order.
    order = {
        chunk["chunk_id"]: i
        for i, chunk in enumerate(selected)
    }

    questions.sort(
        key=lambda q: order[q["source_chunk_id"]]
    )

    save_progress(questions, args.seed)

    print(
        f"\nSaved {len(questions)}/{args.n} questions "
        f"to {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()
