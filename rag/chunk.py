
import json
from pathlib import Path

INPUT = Path("/app/data/processed/documents.json")
OUTPUT = Path("/app/data/processed/chunks.json")

CHUNK_SIZE = 1000
OVERLAP = 150


def split_text(text):
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - OVERLAP

    return chunks


def main():
    documents = json.loads(INPUT.read_text(encoding="utf-8"))
    results = []

    for document in documents:
        for index, text in enumerate(split_text(document["text"])):
            results.append({
                "chunk_id": f"{document['source']}-p{document['page']}-c{index}",
                "source": document["source"],
                "page": document["page"],
                "text": text,
            })

    OUTPUT.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Created {len(results)} chunks")
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
