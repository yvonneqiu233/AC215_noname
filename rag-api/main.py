"""HTTP interface for retrieving source passages from an existing Chroma index.

POST /retrieve embeds a question and returns passages, PDF names, page numbers,
and distances. This service neither rebuilds the index nor generates LLM prose.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

# Import the initialization and retrieval functions from retrieve.py.
from retrieve import initialize, retrieve


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load shared retrieval resources before the server accepts requests."""
    # Initialize the embedding model and ChromaDB connection once at startup,
    # rather than reloading them for every incoming question.
    initialize()

    # Keep these resources available while the API is running.
    yield


# Create the FastAPI application and register its startup lifecycle.
# Uvicorn loads this "app" object through the Dockerfile's main:app command.
app = FastAPI(
    title="PawGuide RAG API",
    description="Retrieve veterinary knowledge from indexed documents.",
    version="0.1.0",
    lifespan=lifespan,
)


class RetrieveRequest(BaseModel):
    """Require a nonempty query and cap the requested number of matches."""
    # Define the expected JSON request body and validate incoming parameters.
    query: str = Field(min_length=1)  # User question; cannot be empty.
    top_k: int = Field(default=3, ge=1, le=20)  # Number of passages to retrieve.


@app.get("/health")
def health():
    """Report API availability after initialization, without rechecking Chroma."""
    # Simple health endpoint to confirm that the API is responding.
    return {"status": "ok"}


@app.post("/retrieve")
def retrieve_endpoint(request: RetrieveRequest):
    """Expose the retrieval results under the response key used by the backend."""
    # Receive a POST request containing a question and top_k.
    # FastAPI validates the input using RetrieveRequest.

    # Call retrieve.py to embed the question and search ChromaDB
    # for the most relevant veterinary passages.
    passages = retrieve(
        query=request.query,
        top_k=request.top_k,
    )

    # Return the retrieved passages and original question as JSON.
    # The backend can then display or use the passages as supporting evidence.
    return {
        "query": request.query,
        "results": passages,
    }
