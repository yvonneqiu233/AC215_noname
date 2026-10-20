from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

# Import the initialization and retrieval functions from retrieve.py.
from retrieve import initialize, retrieve


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize the embedding model and ChromaDB connection once at startup
    initialize()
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
    # Define the expected JSON request body and validate incoming parameters.
    query: str = Field(min_length=1)  
    top_k: int = Field(default=3, ge=1, le=20) 


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/retrieve")
def retrieve_endpoint(request: RetrieveRequest):
    # Receive a POST request containing a question and top_k.

    # Call retrieve.py to embed the question and search ChromaDB
    passages = retrieve(
        query=request.query,
        top_k=request.top_k,
    )

    # Return the retrieved passages and original question as JSON.
    return {
        "query": request.query,
        "results": passages,
    }