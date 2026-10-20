"""Indexing stage 3: encode passages and save their aligned source metadata.

Reads semantic_chunks.json and writes embeddings.npy plus embedding_metadata.json.
Retrieval queries must use the same embedding model and normalization settings.
"""
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# Processed artifacts are shared between the RAG indexing steps.
DATA_DIR = Path("/app/data/processed")

CHUNKS_FILE = DATA_DIR / "semantic_chunks.json"
EMBEDDINGS_FILE = DATA_DIR / "embeddings.npy"
METADATA_FILE = DATA_DIR / "embedding_metadata.json"

# Use the same embedding model later for retrieval queries.
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    """Save one vector per chunk, preserving row order in the metadata file."""
    # Load the passages produced by the semantic chunking step.
    chunks = json.loads(
        CHUNKS_FILE.read_text(encoding="utf-8")
    )

    if not chunks:
        raise ValueError("No chunks found.")

    model = SentenceTransformer(MODEL_NAME)

    # Keep the original chunk order so vectors align with their metadata.
    texts = [chunk["text"] for chunk in chunks]

    # Encode each chunk as a vector; normalization enables cosine-based comparisons.
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # Save the vector matrix separately for loading into ChromaDB.
    np.save(EMBEDDINGS_FILE, embeddings)

    metadata = {
        "model": MODEL_NAME,
        "dimension": int(embeddings.shape[1]),  # MiniLM produces 384 values per chunk.
        "count": len(chunks),
        "chunks": chunks,  # Preserve source, page, IDs, and text for retrieval.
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
