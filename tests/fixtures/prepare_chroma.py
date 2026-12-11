
"""Populate a small ChromaDB collection for CI integration tests."""

import time

import chromadb
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "veterinary_knowledge_semantic"


def connect():
    # Wait for the ChromaDB HTTP server to become available.
    for attempt in range(60):
        try:
            client = chromadb.HttpClient(
                host="chromadb",
                port=8000,
            )
            client.heartbeat()
            return client

        except Exception:
            print(f"Waiting for ChromaDB: attempt {attempt + 1}")
            time.sleep(2)

    raise RuntimeError("ChromaDB did not become available")


def main():
    client = connect()

    # Synthetic passages for software testing, not clinical evaluation.
    documents = [
        "Test passage about monitoring puppy diarrhea and hydration.",
        "Test passage about puppy appetite and digestive symptoms.",
        "Test passage about stool consistency and bowel movements.",
        "Test passage about vomiting and gastrointestinal symptoms.",
        "Test passage about daily puppy activity and diet.",
        "Test passage about drinking water and hydration.",
        "Test passage about changes in puppy behavior.",
        "Test passage about recording digestive health observations.",
    ]

    # Use the same encoder and normalization as the production RAG API.
    model = SentenceTransformer(MODEL_NAME)

    embeddings = model.encode(
        documents,
        normalize_embeddings=True,
    ).tolist()

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )

    collection.upsert(
        ids=[f"ci-chunk-{i}" for i in range(len(documents))],
        documents=documents,
        embeddings=embeddings,
        metadatas=[
            {
                "source": "synthetic-ci-fixture.pdf",
                "page": i + 1,
            }
            for i in range(len(documents))
        ],
    )

    print(f"Collection: {collection.name}")
    print(f"Total chunks: {collection.count()}")


if __name__ == "__main__":
    main()
