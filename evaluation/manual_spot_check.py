
import csv
import json
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parent
API_URL = "http://127.0.0.1:8000/ask"

data = json.loads(
    (BASE / "questions.json").read_text(encoding="utf-8")
)

selected = data["questions"]

output_dir = BASE / "results"
output_dir.mkdir(parents=True, exist_ok=True)

rows = []

for item in selected:
    print(f"Evaluating {item['question_id']}: {item['question']}")

    try:
        response = requests.post(
            API_URL,
            json={
                "question": item["question"],
                "top_k": 3,
            },
            timeout=240,
        )
        response.raise_for_status()
        result = response.json()

        rows.append({
            "question_id": item["question_id"],
            "question": item["question"],
            "reference_source": item.get("source", ""),
            "reference_page": item.get("page", ""),
            "reference_chunk_id": item.get("source_chunk_id", ""),
            "answer": result.get("answer", ""),
            "passages": json.dumps(
                result.get("passages", []),
                ensure_ascii=False,
            ),
            "evidence_sufficient": result.get(
                "retrieval_evaluation", {}
            ).get("evidence_sufficient"),
            "retry_performed": result.get(
                "retrieval_evaluation", {}
            ).get("retry_performed"),
            "llm_faithful": result.get(
                "faithfulness_evaluation", {}
            ).get("faithful"),
            "manual_relevance": "",
            "manual_faithfulness": "",
            "manual_clinical_appropriateness": "",
            "manual_citation_correctness": "",
            "notes": "",
        })

    except Exception as exc:
        print(f"Failed: {exc}")

if not rows:
    raise RuntimeError("No successful evaluations")

output = output_dir / "manual_spot_check.csv"

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved {len(rows)} results to {output}")
