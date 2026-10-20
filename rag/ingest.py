"""Indexing stage 1: convert restored PDFs into cleaned, source-tagged pages.

Reads /app/data/raw/*.pdf and writes /app/data/processed/documents.json.
This extracts selectable text only; it does not perform OCR on scanned pages.
"""
from pathlib import Path
import json
import fitz  # PyMuPDF: extract text from PDF pages
import re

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
    """Collect nonempty pages in deterministic PDF order for the next stage."""
    # Create the output directory if this is the first pipeline run.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Sort PDFs for consistent processing order across runs.
    pdf_files = sorted(RAW_DIR.glob('*.pdf'))

    if not pdf_files:
        raise FileNotFoundError(f'No PDF files found in {RAW_DIR}')

    documents = []

    for pdf_path in pdf_files:
        print(f'Processing: {pdf_path.name}')
        # Extend adds each page record individually to the shared list.
        documents.extend(extract_pdf(pdf_path))

    output_path = OUTPUT_DIR / 'documents.json'

    # This JSON becomes the input to chunk.py in the RAG indexing pipeline.
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)

    print(f'Extracted {len(documents)} pages')
    print(f'Saved to {output_path}')


if __name__ == '__main__':
    main()
