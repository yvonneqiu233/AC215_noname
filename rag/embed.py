
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path("/app/data/processed/chunks.json")
DB_PATH = "/app/data/chroma_db"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "veterinary_knowledge"


def main():
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))

    if not chunks:
        raise ValueError("No chunks found. Run ingestion and chunking first.")

    print(f"Loaded {len(chunks)} chunks", flush=True)

    # Load the embedding model
    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]

    # Generate embeddings
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    print(f"Embedding shape: {embeddings.shape}", flush=True)

    # Connect to persistent ChromaDB
    client = chromadb.PersistentClient(path=DB_PATH)

    # Recreate collection so old chunks do not remain
    try:
        client.delete_collection(COLLECTION_NAME)
    except chromadb.errors.NotFoundError:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Store vectors, texts, and metadata
    collection.add(
        ids=[chunk["chunk_id"] for chunk in chunks],
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=[
            {
                "source": chunk["source"],
                "page": chunk["page"],
                "embedding_model": MODEL_NAME,
            }
            for chunk in chunks
        ],
    )

    print(f"Stored {collection.count()} chunks in ChromaDB", flush=True)
    print(f"Database location: {DB_PATH}", flush=True)


if __name__ == "__main__":
    main()
