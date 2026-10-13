
from pathlib import Path
import json
import fitz  # PyMuPDF

RAW_DIR = Path("/app/data/raw")
OUTPUT_DIR = Path("/app/data/processed")


def extract_pdf(pdf_path):
    pages = []

    with fitz.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()

            if not text:
                continue

            pages.append({
                "source": pdf_path.name,
                "page": page_number,
                "text": text,
            })

    return pages


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    documents = []

    for pdf_path in sorted(RAW_DIR.glob("*.pdf")):
        print(f"Processing: {pdf_path.name}")
        documents.extend(extract_pdf(pdf_path))

    output_path = OUTPUT_DIR / "documents.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)

    print(f"Extracted {len(documents)} pages")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
