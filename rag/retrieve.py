
import sys

import chromadb
from sentence_transformers import SentenceTransformer

DB_PATH = "/app/data/chroma_db"
COLLECTION_NAME = "veterinary_knowledge"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Load once when the service starts, not for every question
model = None
collection = None


def initialize():
    global model, collection

    if model is None:
        model = SentenceTransformer(MODEL_NAME)

    if collection is None:
        client = chromadb.PersistentClient(path=DB_PATH)
        collection = client.get_collection(COLLECTION_NAME)


def retrieve(query, top_k=3):
    initialize()

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    passages = []

    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        passages.append({
            "source": metadata["source"],
            "page": metadata["page"],
            "text": text,
            "distance": distance,
        })

    return passages


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]).strip()

    if not query:
        raise SystemExit(
            'Usage: python retrieve.py "Your question here"'
        )

    for passage in retrieve(query):
        print(passage)
