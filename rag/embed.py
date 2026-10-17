
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("/app/data/processed")

CHUNKS_FILE = DATA_DIR / "semantic_chunks.json"
EMBEDDINGS_FILE = DATA_DIR / "embeddings.npy"
METADATA_FILE = DATA_DIR / "embedding_metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    chunks = json.loads(
        CHUNKS_FILE.read_text(encoding="utf-8")
    )

    if not chunks:
        raise ValueError("No chunks found.")

    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    np.save(EMBEDDINGS_FILE, embeddings)

    versions = {chunk["dataset_version"] for chunk in chunks}

    if len(versions) != 1:
        raise ValueError(f"Expected one dataset version, got: {versions}")

    metadata = {
        "dataset_version": versions.pop(),
        "model": MODEL_NAME,
        "dimension": int(embeddings.shape[1]),
        "count": len(chunks),
        "chunks": chunks,
    }

    METADATA_FILE.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Embedded {len(chunks)} chunks")
    print(f"Embedding dimensions: {embeddings.shape[1]}")
    print(f"Saved vectors to {EMBEDDINGS_FILE}")
    print(f"Saved metadata to {METADATA_FILE}")


if __name__ == "__main__":
    main()
