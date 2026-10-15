
import json
import os
from pathlib import Path

import chromadb
import numpy as np

DATA_DIR = Path("/app/data/processed")

EMBEDDINGS_FILE = DATA_DIR / "embeddings.npy"
METADATA_FILE = DATA_DIR / "embedding_metadata.json"

CHROMA_HOST = os.getenv("CHROMA_HOST", "chromadb")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))

COLLECTION_NAME = "veterinary_knowledge_semantic"


def main():
    embeddings = np.load(EMBEDDINGS_FILE)

    metadata = json.loads(
        METADATA_FILE.read_text(encoding="utf-8")
    )

    chunks = metadata["chunks"]

    if len(embeddings) != len(chunks):
        raise ValueError(
            "Embedding count does not match chunk count."
        )

    if embeddings.shape[1] != metadata["dimension"]:
        raise ValueError(
            "Embedding dimension does not match metadata."
        )

    client = chromadb.HttpClient(
        host=CHROMA_HOST,
        port=CHROMA_PORT,
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 100

    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        batch = chunks[start:end]

        collection.upsert(
            ids=[chunk["chunk_id"] for chunk in batch],
            embeddings=embeddings[start:end].tolist(),
            documents=[chunk["text"] for chunk in batch],
            metadatas=[
                {
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "embedding_model": metadata["model"],
                }
                for chunk in batch
            ],
        )

    print(f"Loaded {len(chunks)} chunks into ChromaDB")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Collection count: {collection.count()}")


if __name__ == "__main__":
    main()
