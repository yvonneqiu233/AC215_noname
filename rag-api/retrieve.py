import os

import chromadb
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Configure the embedding model
# Use the same model used to generate document embeddings.
# --------------------------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------
# 2. Configure dataset versioning
#
# DVC tracks the original PDF dataset in GCS.
# DATASET_VERSION identifies which indexed dataset
# the retrieval API should query.
#
# Example:
# rag-data-v1
# -> veterinary_knowledge_semantic_rag_data_v1
# --------------------------------------------------

DATASET_VERSION = os.environ["DATASET_VERSION"]

COLLECTION_PREFIX = "veterinary_knowledge_semantic"

COLLECTION_NAME = (
    f"{COLLECTION_PREFIX}_"
    f"{DATASET_VERSION.replace('-', '_')}"
)


# --------------------------------------------------
# 3. Configure the ChromaDB connection
# The hostname and port are provided by Docker Compose.
# --------------------------------------------------

CHROMA_HOST = os.getenv("CHROMA_HOST", "chromadb")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))


# --------------------------------------------------
# 4. Initialize global model and collection objects
# These are loaded once when FastAPI starts.
# --------------------------------------------------

model = None
collection = None


def initialize():
    global model, collection

    # Load the embedding model used for similarity search.
    model = SentenceTransformer(MODEL_NAME)

    # Connect to the running ChromaDB service.
    client = chromadb.HttpClient(
        host=CHROMA_HOST,
        port=CHROMA_PORT,
    )

    # Retrieve the collection for the requested dataset version.
    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print(
        f"Connected to ChromaDB: "
        f"{COLLECTION_NAME} ({collection.count()} chunks)"
    )


# --------------------------------------------------
# 5. Retrieve relevant passages
# Convert the user query into an embedding and search
# the version-specific ChromaDB collection.
# --------------------------------------------------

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

    # --------------------------------------------------
    # 6. Format retrieved passages
    # Return the source PDF, page number, dataset version,
    # passage text, and cosine distance.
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
            "dataset_version": metadata["dataset_version"],
            "text": text,
            "distance": distance,
        })

    return passages
