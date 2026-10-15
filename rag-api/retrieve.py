
import os

import chromadb
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "veterinary_knowledge_semantic"

CHROMA_HOST = os.getenv("CHROMA_HOST", "chromadb")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))

model = None
collection = None


def initialize():
    global model, collection

    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.HttpClient(
        host=CHROMA_HOST,
        port=CHROMA_PORT,
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print(
        f"Connected to ChromaDB: "
        f"{COLLECTION_NAME} ({collection.count()} chunks)"
    )


def retrieve(query, top_k=3):
    if model is None or collection is None:
        initialize()

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k,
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
