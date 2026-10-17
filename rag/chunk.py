
import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

INPUT = Path("/app/data/processed/documents.json")
OUTPUT = Path("/app/data/processed/semantic_chunks.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MAX_CHARS = 1200
MIN_CHARS = 250
SIMILARITY_THRESHOLD = 0.55


def split_sentences(text):
    """Split text into sentences using punctuation."""
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def merge_short_chunks(chunks, min_chars=250, max_chars=1200):
    """Merge short chunks with neighboring chunks when possible."""
    merged = []

    for chunk in chunks:
        if not merged:
            merged.append(chunk)
            continue

        if len(chunk) < min_chars:
            combined = merged[-1] + " " + chunk

            if len(combined) <= max_chars:
                merged[-1] = combined
            else:
                merged.append(chunk)
        else:
            merged.append(chunk)

    # Merge a short first chunk forward when possible.
    if len(merged) > 1 and len(merged[0]) < min_chars:
        combined = merged[0] + " " + merged[1]

        if len(combined) <= max_chars:
            merged = [combined] + merged[2:]

    return merged


def is_noise_chunk(text):
    """Identify obvious PDF headings or navigation fragments."""
    cleaned = " ".join(text.split()).strip()

    if not cleaned:
        return True

    # Standalone page numbers
    if re.fullmatch(r"\d+", cleaned):
        return True

    # Very short navigation fragments, e.g. "5 Care"
    if re.fullmatch(r"\d+\s+[A-Za-z ]+", cleaned) and len(cleaned) < 30:
        return True

    return False


def semantic_chunk(text, model):
    sentences = split_sentences(text)

    if not sentences:
        return []

    embeddings = model.encode(
        sentences,
        normalize_embeddings=True,
    )

    chunks = []
    current_sentences = [sentences[0]]

    for i in range(1, len(sentences)):
        current_text = " ".join(current_sentences)
        next_sentence = sentences[i]

        similarity = float(
            np.dot(embeddings[i - 1], embeddings[i])
        )

        should_split = (
            len(current_text) >= MIN_CHARS
            and similarity < SIMILARITY_THRESHOLD
        )

        exceeds_max = (
            len(current_text) + len(next_sentence) + 1
            > MAX_CHARS
        )

        if should_split or exceeds_max:
            chunks.append(current_text)
            current_sentences = [next_sentence]
        else:
            current_sentences.append(next_sentence)

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return merge_short_chunks(chunks, MIN_CHARS, MAX_CHARS)


def main():
    documents = json.loads(
        INPUT.read_text(encoding="utf-8")
    )

    model = SentenceTransformer(MODEL_NAME)
    results = []

    for document in documents:
        chunks = semantic_chunk(document["text"], model)

        for index, text in enumerate(chunks):
            if is_noise_chunk(text):
                continue
            results.append({
                "chunk_id": (
                    f"{document['dataset_version']}-"
                    f"{document['source']}"
                    f"-p{document['page']}"
                    f"-s{index}"
                ),
                "source": document["source"],
                "page": document["page"],
                "dataset_version": document["dataset_version"],
                "text": text,
            })

    OUTPUT.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Created {len(results)} semantic chunks")
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
