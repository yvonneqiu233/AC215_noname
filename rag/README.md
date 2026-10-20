# RAG Data Pipeline

## Purpose

This component prepares veterinary reference documents for semantic retrieval in PawGuide. It ingests PDF sources, extracts text, creates semantic chunks, generates vector embeddings, and loads them into ChromaDB. The retrieval service is documented separately in [`rag-api/README.md`](../rag-api/README.md).

## Pipeline

```text
Versioned source PDFs (data/raw)
    -> PDF text extraction (ingest.py)
    -> Semantic chunking (chunk.py)
    -> Embedding generation (embed.py)
    -> ChromaDB loading (load.py)
    -> Searchable vector collection
```

The orchestration entry point is `run_pipeline.py`. The pipeline is containerized with `rag/Dockerfile` and configured through the root Docker Compose file. Check the Compose service definition before running, because the exact service name and mounts can change.

## Data and model

- Initial corpus: `puppy_book_1.pdf` and `puppy_book_2.pdf`.
- Chunking: semantic chunking; an earlier verified run produced **376 chunks** (mean approximately 394 characters; median approximately 347 characters).
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`.
- Embedding dimensionality: **384**.
- ChromaDB collection: `veterinary_knowledge_semantic`.
- Chunk metadata includes a document identifier and page/segment provenance; verify the current schema in the ingestion and loading scripts before documenting exact field names.

These figures describe a recorded pipeline run; a rerun after data or code changes may produce different counts.

## Reproduce the pipeline

From the repository root:

```bash
docker compose config --services
# Start ChromaDB and any required initialization service first:
docker compose up -d chromadb
docker compose run --rm rag-pipeline
```

## Verification and artifacts

A successful run should provide evidence for each stage: source-document ingestion, chunk count, embedding shape, successful ChromaDB load, and at least one query returning relevant passages with source/page metadata. 

## Versioning

Raw input documents, intermediate chunks, embeddings, and ChromaDB snapshot are tracked using DVC with a Google Cloud Storage remote. The Git commit tracks code and DVC metadata, while GCS holds the DVC-managed data objects. Run `dvc pull` to restore the required raw-data version before ingestion. Record the Git commit, DVC-tracked inputs, embedding model, and collection name for each experiment.

## Next improvements

Expand and review veterinary sources; validate document/page provenance; add retrieval relevance evaluation and citations; version intermediate artifacts and ChromaDB snapshots if required for faster reproducibility.
