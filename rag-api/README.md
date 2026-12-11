# RAG Retrieval API

## Purpose

The RAG Retrieval API is a FastAPI service that retrieves relevant veterinary information from PawGuide's ChromaDB vector database. It receives user queries, generates query embeddings, performs similarity searches, and returns relevant passages with source metadata.

This service focuses on **retrieval rather than LLM-generated responses**.

## Architecture

```text
Streamlit Frontend (:8501)
        |
        v
PawGuide Backend (:8000)
        | POST /ask
        v
RAG Retrieval API (:8001)
        | POST /retrieve
        v
ChromaDB (:8000 internally, :8002 on host)
        |
        v
Retrieved Passages + Source Metadata
```

The service consists of:

- `main.py`: Defines the FastAPI application, request validation, and HTTP endpoints.
- `retrieve.py`: Initializes the embedding model and ChromaDB connection and performs vector similarity searches.
- `Dockerfile`: Containerizes the retrieval service.
- `pyproject.toml` and `uv.lock`: Define and lock Python dependencies for reproducibility.

### Embedding Model and Vector Database

- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Embedding dimensions:** 384
- **Vector database:** ChromaDB
- **Collection:** `veterinary_knowledge_semantic`

The retrieval API uses the same embedding model as the indexing pipeline to maintain consistency between document and query embeddings.

## Running with Docker Compose

From the repository root:

```bash
docker compose up --build -d
```

Check service status:

```bash
docker compose ps
```

Inspect RAG API logs:

```bash
docker compose logs --tail=100 rag-api
```

### Service Configuration

| Service | Host Port | Container Port | Internal Docker Address |
|---|---|---|---|
| RAG API | 8001 | 8001 | `http://rag-api:8001` |
| ChromaDB | 8002 | 8000 | `http://chromadb:8000` |
| Backend | 8000 | 8000 | `http://backend:8000` |
| Frontend | 8501 | 8501 | `http://frontend:8501` |

The RAG API connects to ChromaDB using the following environment variables:

```yaml
CHROMA_HOST: chromadb
CHROMA_PORT: "8000"
```

Docker Compose handles communication between containers through service names.

## API Endpoints

### GET `/health`

Checks whether the RAG API is responding.

```bash
curl http://localhost:8001/health
```

Expected response:

```json
{
  "status": "ok"
}
```

### POST `/retrieve`

Accepts a veterinary question and returns relevant passages from ChromaDB.

**Request parameters:**

| Parameter | Type | Description |
|---|---|---|
| `query` | string | Required, nonempty search question |
| `top_k` | integer | Number of passages to retrieve (default: 3; range: 1–20) |

**Example request:**

```bash
curl -X POST http://localhost:8001/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are common symptoms of digestive problems in dogs?",
    "top_k": 3
  }'
```

The API returns a JSON object containing the original query and the retrieval results:

```json
{
  "query": "What are common symptoms of digestive problems in dogs?",
  "results": [
    "..."
  ]
}
```

The `results` array is populated by `retrieve.py`. The actual result structure and metadata depend on the retrieval implementation.

### Interactive API Documentation

FastAPI automatically generates interactive documentation at:

http://localhost:8001/docs

This interface allows users to test the `/health` and `/retrieve` endpoints directly.

## Integration with PawGuide

The RAG API is connected to the main PawGuide backend through Docker Compose:

```yaml
RAG_API_URL: http://rag-api:8001
```

When a user submits a question through the Streamlit application:

1. The frontend sends a `POST /ask` request to the main backend.
2. The backend forwards the query to the RAG API.
3. The RAG API embeds the query using the sentence-transformer model.
4. ChromaDB performs a vector similarity search.
5. The retrieved passages are returned through the backend and displayed in the frontend.

The frontend is accessible at http://localhost:8501.

## Milestone 2: Retrieval Evidence

To demonstrate the end-to-end retrieval workflow, run:

```bash
mkdir -p rag-api/evidence

curl -sS -f -X POST http://localhost:8001/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are common symptoms of digestive problems in dogs?",
    "top_k": 3
  }' | tee rag-api/evidence/retrieval_example.json
```

This command saves the actual API response for reproducibility.

The retrieval example should demonstrate:

- Successful query embedding and vector database search
- Retrieved veterinary passages
- Source document and page metadata, where available
- Successful communication between the RAG API and ChromaDB

The saved output provides evidence of a functional retrieval pipeline, beyond simply showing that the API container is running.

## Limitations and Future Improvements

The current implementation focuses on retrieving relevant veterinary passages rather than generating complete medical answers.

Future improvements include evaluating retrieval relevance, improving source attribution, handling out-of-scope queries, and integrating an LLM to generate evidence-grounded responses with additional factuality and safety checks.