
"""Evaluate source-grounded retrieval quality for PawGuide."""

import argparse
import json
import os
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_FILE = ROOT / "evaluation/questions.json"
RESULTS_DIR = ROOT / "evaluation/results"

RAG_API_URL = os.getenv(
    "RAG_API_URL",
    "http://localhost:8001",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    data = json.loads(
        QUESTIONS_FILE.read_text(encoding="utf-8")
    )
    questions = data["questions"]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for i, item in enumerate(questions, start=1):
        response = requests.post(
            f"{RAG_API_URL}/retrieve",
            json={
                "query": item["question"],
                "top_k": args.top_k,
            },
            timeout=120,
        )
        response.raise_for_status()

        payload = response.json()

        # Supports either a wrapped or direct list response.
        passages = payload["results"]

        retrieved_ids = [
            passage["chunk_id"]
            for passage in passages
        ]

        target_id = item["source_chunk_id"]

        rank = (
            retrieved_ids.index(target_id) + 1
            if target_id in retrieved_ids
            else None
        )

        results.append({
            "question_id": item["question_id"],
            "question": item["question"],
            "source_chunk_id": target_id,
            "source_rank": rank,
            "retrieved_passages": passages,
        })

        print(
            f"[{i}/{len(questions)}] "
            f"Source rank: {rank or 'Not found'}"
        )

    n = len(results)

    summary = {
        "n_questions": n,
        "hit_at_3": sum(
            r["source_rank"] is not None
            and r["source_rank"] <= 3
            for r in results
        ) / n,
        "hit_at_5": sum(
            r["source_rank"] is not None
            and r["source_rank"] <= 5
            for r in results
        ) / n,
        "hit_at_10": sum(
            r["source_rank"] is not None
            and r["source_rank"] <= 10
            for r in results
        ) / n,
        "mrr_at_10": sum(
            1 / r["source_rank"]
            if r["source_rank"] is not None
            and r["source_rank"] <= 10
            else 0
            for r in results
        ) / n,
    }

    (RESULTS_DIR / "retrieval_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nRetrieval Evaluation Summary")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
