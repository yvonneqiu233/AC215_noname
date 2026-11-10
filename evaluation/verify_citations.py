
import csv
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
INPUT = BASE / "results" / "manual_spot_check.csv"
OUTPUT = BASE / "results" / "citation_verification.csv"

results = []

with INPUT.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    answer = row["answer"]
    passages = json.loads(row["passages"])

    # Extract unique citation numbers
    citations = sorted({
    int(n)
    for group in re.findall(r"\[([\d,\s]+)\]", answer)
    for n in re.findall(r"\d+", group)
})

    if not citations:
        results.append({
            "question_id": row["question_id"],
            "citation": "",
            "valid_number": "",
            "source": "",
            "chunk_id": "",
            "page": "",
            "claim_supported": "",
            "notes": "No citations (fallback or rejected answer)",
        })
        continue

    for number in citations:
        valid = 1 <= number <= len(passages)
        passage = passages[number - 1] if valid else {}

        results.append({
            "question_id": row["question_id"],
            "citation": f"[{number}]",
            "valid_number": "Pass" if valid else "Fail",
            "source": passage.get("source", ""),
            "chunk_id": passage.get("chunk_id", ""),
            "page": passage.get("page", ""),
            "claim_supported": "",
            "notes": "",
        })

with OUTPUT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print(f"Saved {len(results)} records to {OUTPUT}")
