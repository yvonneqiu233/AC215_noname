import os

import chromadb
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Configure the embedding model
# Use the same pretrained model as the indexing pipeline
# so query and document embeddings share the same space.
# --------------------------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------
# 2. Define the ChromaDB collection
# This collection stores the veterinary document embeddings
# previously generated and loaded by the indexing pipeline.
# --------------------------------------------------

COLLECTION_NAME = "veterinary_knowledge_semantic"


# --------------------------------------------------
# 3. Configure the ChromaDB connection
# Docker Compose provides the hostname and internal port.
# --------------------------------------------------

CHROMA_HOST = os.getenv("CHROMA_HOST", "chromadb")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))


# --------------------------------------------------
# 4. Initialize the embedding model and collection
# Called by the FastAPI lifespan function at startup
# to avoid reloading the model for every request.
# --------------------------------------------------

model = None
collection = None


def initialize():
    global model, collection

    # Load the pretrained sentence embedding model.
    model = SentenceTransformer(MODEL_NAME)

    # Connect to the ChromaDB service through the Docker network.
    client = chromadb.HttpClient(
        host=CHROMA_HOST,
        port=CHROMA_PORT,
    )

    # Access the collection populated by rag/load.py.
    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print(
        f"Connected to ChromaDB: "
        f"{COLLECTION_NAME} ({collection.count()} chunks)"
    )


# --------------------------------------------------
# 5. Retrieve relevant veterinary passages
# Embed the user question and use ChromaDB to search
# for the nearest document vectors.
# --------------------------------------------------

def retrieve(query, top_k=3):
    # Initialize resources if retrieval is called before API startup.
    if model is None or collection is None:
        initialize()

    # Encode the query using the same model and normalization
    # settings used for document embeddings.
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
    )

    # ChromaDB performs the nearest-neighbor search and returns
    # the top-k passages with metadata and cosine distances.
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    # --------------------------------------------------
    # 6. Format retrieval results
    # Preserve the source PDF and page for traceability.
    # Lower cosine distance indicates greater vector similarity.
    # --------------------------------------------------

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