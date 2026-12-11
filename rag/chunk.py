"""Indexing stage 2: split cleaned PDF pages into retrievable passages.

Reads documents.json and writes semantic_chunks.json in /app/data/processed.
Chunks stay within a source page so every retrieved passage has a page citation.
"""
import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# Input from PDF ingestion; output used by the embedding stage.
INPUT = Path("/app/data/processed/documents.json")
OUTPUT = Path("/app/data/processed/semantic_chunks.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# Size bounds are in characters, not model tokens.
MAX_CHARS = 1200
MIN_CHARS = 250
SIMILARITY_THRESHOLD = 0.55


def split_sentences(text):
    """Split on punctuation followed by whitespace."""
    # The lookbehind keeps punctuation with its sentence.
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def merge_short_chunks(chunks, min_chars=250, max_chars=1200):
    """Combine short chunks with neighbors when they fit."""
    merged = []

    for chunk in chunks:
        if not merged:
            merged.append(chunk)
            continue

        # Merge small fragments backward to retain useful context.
        if len(chunk) < min_chars:
            combined = merged[-1] + " " + chunk
            if len(combined) <= max_chars:
                merged[-1] = combined
            else:
                merged.append(chunk)
        else:
            merged.append(chunk)

    # The first chunk has no previous neighbor, so try merging forward.
    if len(merged) > 1 and len(merged[0]) < min_chars:
        combined = merged[0] + " " + merged[1]
        if len(combined) <= max_chars:
            merged = [combined] + merged[2:]

    return merged


def is_noise_chunk(text):
    """Filter obvious page numbers and short navigation fragments."""
    # Normalize whitespace before checking for PDF artifacts.
    cleaned = " ".join(text.split()).strip()

    if not cleaned:
        return True

    if re.fullmatch(r"\d+", cleaned):
        return True

    if re.fullmatch(r"\d+\s+[A-Za-z ]+", cleaned) and len(cleaned) < 30:
        return True

    return False


def semantic_chunk(text, model):
    """Group sentences using adjacent similarity and a character-size target.

    Individual sentences are never cut, so a single long sentence can exceed
    MAX_CHARS. The simple sentence splitter does not handle all abbreviations.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []

    # Encode each sentence to compare meaning, not just shared words.
    # Normalized vectors let the dot product measure cosine similarity.
    embeddings = model.encode(sentences, normalize_embeddings=True)

    chunks = []
    current_sentences = [sentences[0]]

    for i in range(1, len(sentences)):
        current_text = " ".join(current_sentences)
        next_sentence = sentences[i]

        # Compare consecutive sentences
        similarity = float(np.dot(embeddings[i - 1], embeddings[i]))

        # Avoid semantic splits while the current chunk is still very short.
        should_split = (
            len(current_text) >= MIN_CHARS
            and similarity < SIMILARITY_THRESHOLD
        )
        # Split if the next sentence would push the chunk past the size cap.
        exceeds_max = (
            len(current_text) + len(next_sentence) + 1 > MAX_CHARS
        )

        # Finalize the current chunk, or keep growing it if neither applies.
        if should_split or exceeds_max:
            chunks.append(current_text)

            # Keep the previous sentence for context if it fits
            previous_sentence = current_sentences[-1]

            if len(previous_sentence) + len(next_sentence) + 1 <= MAX_CHARS:
                current_sentences = [previous_sentence, next_sentence]
            else:
                current_sentences = [next_sentence]

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    # A final pass reduces tiny chunks that may retrieve poorly on their own.
    return merge_short_chunks(chunks, MIN_CHARS, MAX_CHARS)


def main():
    """Chunk each page independently and save stable source/page/index IDs."""
    # Ingested PDF pages already contain cleaned text and source metadata.
    documents = json.loads(INPUT.read_text(encoding="utf-8"))
    model = SentenceTransformer(MODEL_NAME)
    results = []

    for document in documents:
        chunks = semantic_chunk(document["text"], model)

        for index, text in enumerate(chunks):
            if is_noise_chunk(text):
                continue

            # Keep source/page metadata for tracing retrieval back to a PDF.
            
            chunk = {
                "chunk_id": (
                    f"{document['source']}"
                    f"-p{document['page']}"
                    f"-s{index}"
                ),
                "source": document["source"],
                "page": document["page"],
                "text": text,
            }

            # Preserve HTML metadata if available
            if "url" in document:
                chunk["url"] = document["url"]

            if "category" in document:
                chunk["category"] = document["category"]

            results.append(chunk)


    # embed.py reads this file to create the vectors loaded into ChromaDB.
    OUTPUT.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Created {len(results)} semantic chunks")
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
