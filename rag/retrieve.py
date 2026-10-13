
import sys

import chromadb
from sentence_transformers import SentenceTransformer

DB_PATH = "/app/data/chroma_db"
COLLECTION_NAME = "veterinary_knowledge"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def retrieve(query, top_k=3):
    # Connect to the existing vector database
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_collection(COLLECTION_NAME)

    print(f"Total indexed chunks: {collection.count()}")

    # Use the SAME embedding model as indexing
    model = SentenceTransformer(MODEL_NAME)

    # Convert the user question into an embedding
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
    )

    # Find the nearest document chunks
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    for i, (text, metadata, distance) in enumerate(
        zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ),
        start=1,
    ):
        print(f"\n{'=' * 60}")
        print(f"RESULT {i}")
        print(f"Source: {metadata['source']}")
        print(f"Page: {metadata['page']}")
        print(f"Cosine distance: {distance:.4f}")
        print(f"Text:\n{text[:1000]}")


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]).strip()

    if not query:
        raise SystemExit(
            'Usage: python retrieve.py "Your question here"'
        )

    retrieve(query)
