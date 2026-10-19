
from pathlib import Path
import json
import fitz  # PyMuPDF
import os
import re


RAW_DIR = Path("/app/data/raw")
OUTPUT_DIR = Path("/app/data/processed")
DATASET_VERSION = os.environ["DATASET_VERSION"]

def clean_text(text):
    # 1. Normalize different newline formats
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 2. Remove extra spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # 3. Remove spaces around newlines
    text = re.sub(r" *\n *", "\n", text)

    # 4. Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 5. Remove leading/trailing whitespace
    return text.strip()

def extract_pdf(pdf_path):
    pages = []

    with fitz.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = clean_text(page.get_text("text"))

            if not text:
                continue

            pages.append({
                "source": pdf_path.name,
                "page": page_number,
                "dataset_version": DATASET_VERSION,
                "text": text,
            })

    return pages



def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {RAW_DIR}")

    documents = []

    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")
        documents.extend(extract_pdf(pdf_path))

    output_path = OUTPUT_DIR / "documents.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)

    print(f"Extracted {len(documents)} pages")
    print(f"Dataset version: {DATASET_VERSION}")
    print(f"Saved to {output_path}")



if __name__ == "__main__":
    main()
