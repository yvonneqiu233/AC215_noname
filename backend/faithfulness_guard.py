
import json
import os

from google import genai
from google.genai import types


def evaluate_faithfulness(question: str, answer: str, passages: list[dict]) -> dict:
    client = genai.Client(
        vertexai=True,
        project=os.environ["GCP_PROJECT"],
        location=os.getenv("GCP_LOCATION", "global"),
    )

    evidence = "\n\n".join(
        f"[{i}] Source: {p['source']}, page: {p['page']}\n{p['text']}"
        for i, p in enumerate(passages, start=1)
    )

    prompt = f"""
You are evaluating the faithfulness of a veterinary RAG answer.

Determine whether every factual claim in the generated answer is
supported by the supplied veterinary passages.

Question:
{question}

Retrieved evidence:
{evidence}

Generated answer:
{answer}

Rules:
1. Evaluate factual claims against the supplied passages only.
2. A claim is supported if directly stated or reasonably entailed.
3. Flag unsupported claims, contradictions, and overgeneralizations.
4. Pay particular attention to medication doses, treatments,
   diagnostic claims, and urgency recommendations.
5. Do not use your own veterinary knowledge to fill evidence gaps.
6. Ignore generic disclaimers that make no factual medical claims.
7. Do not assume that a citation makes a claim supported.

Return JSON with:
- faithful: boolean (true only if all factual claims are supported)
- unsupported_claims: list of strings
- reason: brief explanation
"""

    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )

    result = json.loads(response.text)

    if not isinstance(result.get("faithful"), bool):
        raise ValueError("Invalid faithfulness judgment")

    if not isinstance(result.get("unsupported_claims"), list):
        raise ValueError("Invalid unsupported claims")

    if not isinstance(result.get("reason"), str):
        raise ValueError("Invalid faithfulness reason")

    return result
