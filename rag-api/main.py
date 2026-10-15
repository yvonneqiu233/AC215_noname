
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from retrieve import initialize, retrieve


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize the embedding model and ChromaDB at startup
    initialize()
    yield


app = FastAPI(
    title="PawGuide RAG API",
    description="Retrieve veterinary knowledge from indexed documents.",
    version="0.1.0",
    lifespan=lifespan,
)


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/retrieve")
def retrieve_endpoint(request: RetrieveRequest):
    passages = retrieve(
        query=request.query,
        top_k=request.top_k,
    )

    return {
        "query": request.query,
        "results": passages,
    }
