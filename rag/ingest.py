"""Indexing stage 1: convert restored PDFs into cleaned, source-tagged pages.

Reads /app/data/raw/*.pdf and writes /app/data/processed/documents.json.
This extracts selectable text only; it does not perform OCR on scanned pages.
"""
from pathlib import Path
import json
import fitz  # PyMuPDF: extract text from PDF pages
import re
from ingest_html import extract_html

# Docker mounts the DVC-tracked PDFs here; processed files are written separately.
RAW_DIR = Path('/app/data/raw')
OUTPUT_DIR = Path('/app/data/processed')

def clean_text(text):
    """Normalize PDF-extracted text before semantic chunking."""
    # PDFs may contain different newline conventions depending on their source.
    text = text.replace('\r\n', '\n').replace('\r', '\n')

    # Collapse repeated spaces and tabs without removing line boundaries.
    text = re.sub(r'[ \t]+', ' ', text)

    # Remove spaces immediately before/after a newline.
    text = re.sub(r' *\n *', '\n', text)

    # Keep paragraph breaks but collapse runs of three or more newlines.
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def extract_pdf(pdf_path):
    """Extract one record per nonempty PDF page, preserving its source metadata."""
    pages = []

    # The context manager closes the PDF after all pages are processed.
    with fitz.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            # PyMuPDF extracts selectable text; scanned/image-only pages may be empty.
            text = clean_text(page.get_text('text'))

            if not text:
                continue

            # Source and page are carried into chunks and retrieval results for traceability.
            pages.append({
                'source': pdf_path.name,
                'page': page_number,
                'text': text,
            })

    return pages


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    documents = []

    # ---------------------------------------
    # 1. Existing PDF ingestion
    # ---------------------------------------
    pdf_files = sorted(RAW_DIR.glob("*.pdf"))

    for pdf_path in pdf_files:
        print(f"Processing PDF: {pdf_path.name}")
        documents.extend(extract_pdf(pdf_path))

    # ---------------------------------------
    # 2. New HTML ingestion
    # ---------------------------------------
    manifest_path = Path(__file__).parent / "merck_dog_sources.json"

    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            sources = json.load(f)["sources"]

        for source in sources:
            if not source.get("approved", False):
                continue

            print(f"Processing HTML: {source['id']}")

            try:
                article = extract_html(source["url"])

                documents.append({
                    "source": source["id"],
                    "page": 1,
                    "text": clean_text(article["text"]),
                    "url": source["url"],
                    "category": source.get("category", "general"),
                })

            except Exception as e:
                print(f"HTML failed: {source['id']}: {e}")

    if not documents:
        raise RuntimeError("No documents were ingested")

    output_path = OUTPUT_DIR / "documents.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)

    print(f"Extracted {len(documents)} records")
    print(f"Saved to {output_path}")

if __name__ == '__main__':
    main()
