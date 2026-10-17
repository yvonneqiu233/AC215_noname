import json
import os
from pathlib import Path

import chromadb
import numpy as np


# --------------------------------------------------
# 1. Define paths for processed RAG data
# These files are generated from the DVC-tracked PDFs.
# --------------------------------------------------

DATA_DIR = Path("/app/data/processed")

EMBEDDINGS_FILE = DATA_DIR / "embeddings.npy"
METADATA_FILE = DATA_DIR / "embedding_metadata.json"


# --------------------------------------------------
# 2. Configure the ChromaDB connection
# Docker Compose provides the ChromaDB service hostname.
# --------------------------------------------------

CHROMA_HOST = os.getenv("CHROMA_HOST", "chromadb")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))

COLLECTION_PREFIX = "veterinary_knowledge_semantic"


def main():

    # --------------------------------------------------
    # 3. Load embeddings and metadata
    # The metadata contains the dataset version originally
    # assigned during PDF ingestion.
    # --------------------------------------------------

    embeddings = np.load(EMBEDDINGS_FILE)

    metadata = json.loads(
        METADATA_FILE.read_text(encoding="utf-8")
    )

    chunks = metadata["chunks"]
    dataset_version = metadata["dataset_version"]

    # --------------------------------------------------
    # 4. Validate dataset version consistency
    # All chunks must belong to the same dataset version.
    #
    # DVC tracks the original PDF files separately.
    # This check validates metadata consistency, but
    # does not independently verify the DVC file hashes.
    # --------------------------------------------------

    if any(
        chunk["dataset_version"] != dataset_version
        for chunk in chunks
    ):
        raise ValueError(
            "Chunk dataset versions do not match embedding metadata."
        )

    # --------------------------------------------------
    # 5. Validate embedding dimensions and count
    # Each chunk must have one corresponding embedding.
    # --------------------------------------------------

    if len(embeddings) != len(chunks):
        raise ValueError(
            "Embedding count does not match chunk count."
        )

    if embeddings.shape[1] != metadata["dimension"]:
        raise ValueError(
            "Embedding dimension does not match metadata."
        )

    # --------------------------------------------------
    # 6. Create a version-specific ChromaDB collection
    #
    # Example:
    # rag-data-v1
    # -> veterinary_knowledge_semantic_rag_data_v1
    #
    # This prevents different dataset versions from
    # being stored in the same collection.
    # --------------------------------------------------

    collection_name = (
        f"{COLLECTION_PREFIX}_"
        f"{dataset_version.replace('-', '_')}"
    )

    client = chromadb.HttpClient(
        host=CHROMA_HOST,
        port=CHROMA_PORT,
    )

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # --------------------------------------------------
    # 7. Upload embeddings to ChromaDB in batches
    #
    # Each vector includes:
    # - Source PDF
    # - Page number
    # - Dataset version
    # - Embedding model
    #
    # upsert() inserts new records or updates existing
    # records with the same chunk ID.
    # --------------------------------------------------

    batch_size = 100

    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        batch = chunks[start:end]

        collection.upsert(
            ids=[
                chunk["chunk_id"]
                for chunk in batch
            ],
            embeddings=embeddings[start:end].tolist(),
            documents=[
                chunk["text"]
                for chunk in batch
            ],
            metadatas=[
                {
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "dataset_version": chunk["dataset_version"],
                    "embedding_model": metadata["model"],
                }
                for chunk in batch
            ],
        )

    # --------------------------------------------------
    # 8. Print indexing results for reproducibility
    # These logs help document the indexed dataset version.
    # --------------------------------------------------

    print(f"Loaded {len(chunks)} chunks into ChromaDB")
    print(f"Dataset version: {dataset_version}")
    print(f"Embedding model: {metadata['model']}")
    print(f"Collection: {collection_name}")
    print(f"Collection count: {collection.count()}")


if __name__ == "__main__":
    main()
