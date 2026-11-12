# PawGuide — RAG Evaluation

PawGuide provides **educational** dog-health information from retrieved veterinary references. Its evaluation has two complementary layers: **offline testing** to characterize retrieval and answer quality, and **online request-time guardrails** to prevent unsupported answers from being shown. Passing an LLM judge does **not** establish clinical correctness or safety.

## 1. System overview

```text
OFFLINE (evaluation/; repeatable test runs)
Veterinary source passages → source-derived questions + reference chunks
                             ↓
                  Retrieval metrics (Hit@K, MRR@K)
                             ↓
                  LLM relevance/evidence judge
                             ↓
              /ask spot checks + citation extraction
                             ↓
              Human claim-level/citation review
                             ↓
                  Error analysis and refinements

ONLINE (per user question; backend /ask)
User question
    ↓
RAG API /retrieve (ChromaDB; initial top_k, normally 3)
    ↓
Retrieval guard: passage relevance scores + evidence_sufficient?
    ├── NO → retrieve again with more results (retry_k = min(20, max(8, top_k)))
    │          ↓
    │       judge the expanded set again
    │          ├── still insufficient → safe insufficient-evidence fallback
    │          └── sufficient → continue
    └── YES → continue
    ↓
Filter passages with relevance_score >= 1
    ↓
Gemini answer generation with source-specific [1], [2], ... citations
    ↓
Faithfulness guard: unsupported claims, contradictions, citation support
    ├── FAIL → replace answer with unverified-answer fallback
    └── PASS → return generated answer and selected passages
```

**Important:** The second retrieval pass is a *larger search followed by a new evidence assessment*, not a new model-training run. Currently the online system **does not regenerate the answer after a faithfulness failure**; it returns a fallback instead. The response includes `retrieval_evaluation` and, when generation is reached, `faithfulness_evaluation`. Neither fallback should be counted as a successful grounded answer.

## 2. Online evaluation and response gates

The FastAPI backend (`backend/main.py`, `/ask`) calls the RAG retrieval service (`rag-api`, `/retrieve`). Retrieved records contain `chunk_id`, `source`, `page`, `text`, and `distance`; the backend numbers selected passages for citations. The embedding model and ChromaDB are retrieval infrastructure, not answer verification mechanisms.

**Gate A — Evidence sufficiency (`backend/retrieval_guard.py`).** Gemini assesses passage relevance (0 = irrelevant, 1 = partially relevant, 2 = directly relevant) and whether the retrieved evidence can answer the question. If evidence is insufficient, the backend performs at most **one expanded retrieval** (normally top 8 rather than top 3) and judges again. If still insufficient, it returns an evidence-insufficiency fallback rather than asking the generator to guess. The guard is an LLM judgment, not a calibrated probability.

**Generation (`backend/llm.py`).** When evidence is sufficient, the backend keeps passages scored at least 1 and sends only those passages to the answer generator. The system instructions require evidence-grounded claims, preservation of disease-specific context, precise citation attribution, uncertainty disclosure, veterinary supervision for treatments, and non-invasive first aid with prompt veterinary referral for emergencies. The retrieved text is treated as **untrusted reference content**, not instructions.

**Gate B — Answer faithfulness (`backend/faithfulness_guard.py`).** A second Gemini judge checks whether factual claims are supported by the supplied passages, whether citations point to the passages that support the specific claims, and whether the answer overgeneralizes or invents treatment details. A safety-oriented refusal to recommend an invasive home procedure is not automatically a factual contradiction merely because an older source suggests it; however, this exception does not excuse unsupported medical explanations or incorrect citations. If the check fails, the generated answer is **not returned to the user**; a verification-failure fallback is returned. The current implementation has **no automatic regenerate-and-rejudge loop**.

**Limitations of online guards.** LLM judges can disagree, overlook citation errors, or mistakenly approve unsafe content. Faithfulness to an old source is not the same as clinical validity. These safeguards support conservative educational responses, not veterinary diagnosis or autonomous treatment advice.

## 3. Offline evaluation workflow

Offline scripts operate on a small, source-derived question set and call the local running services where required. Use the project's normal Docker Compose setup before running endpoint-based checks.

| Script / artifact | Purpose | What it measures |
| --- | --- | --- |
| `generate_questions.py` | Build source-derived questions and reference chunk IDs | Test-set construction; reference is a retrieval target, not an exhaustive gold answer |
| `questions.json`, `questions_test.json` | Question sets | Inputs and expected source metadata |
| `evaluate_retrieval.py` | Compare retrieved chunk IDs with source-derived reference chunks | Hit@3, Hit@10, MRR@10 |
| `evaluate_judge.py` | Gemini relevance and sufficiency assessments | Precision@3, nDCG@3, evidence sufficiency rate (LLM-judged) |
| `manual_spot_check.py` | Submit questions to `/ask`; save answers, passages, gate outcomes | End-to-end behavior and human-review columns |
| `verify_citations.py` | Extract citation numbers and map them to returned passages | Citation **number validity**; not automatic claim-level correctness |
| `results/citation_verification_manual.csv` | Human-assisted claim-to-passage review | `Pass`, `Unclear`, `Fail`, `N/A` with explanations |

Example commands, from the repository root (assuming dependencies and API credentials are configured):

```bash
# Bring up the services required by the test
# docker compose up -d --build

python evaluation/evaluate_retrieval.py --help
python evaluation/evaluate_judge.py --help
python evaluation/manual_spot_check.py
python evaluation/verify_citations.py
```

Use the `--help` output for the two metric scripts' required arguments; their exact CLI flags depend on the checked-in version. The last two scripts were used to write `evaluation/results/manual_spot_check.csv` and `evaluation/results/citation_verification.csv`. Save versioned copies before rerunning, since these output filenames may be overwritten. Ensure the citation extractor recognizes grouped citations such as `[1, 2]` and `[2, 3]`.

### How to interpret the measures

- **Hit@K:** fraction of questions for which the designated reference chunk is among the first K retrieved chunks. Other relevant chunks may exist, so this is a conservative, reference-specific measure.
- **MRR@10:** average reciprocal rank of the first designated reference hit in the top 10; zero when absent.
- **Precision@3 / nDCG@3:** relevance judged by Gemini, not clinician-labeled relevance.
- **Evidence sufficiency rate:** proportion of questions for which the online/offline judge finds adequate supporting passages; depends on question wording and judge behavior.
- **Faithfulness pass rate:** passing generated answers / answers actually submitted to the faithfulness judge. Report fallbacks separately rather than silently treating them as passes.
- **Citation-number validity:** citation indices map to returned passages. **Claim-level citation correctness** additionally requires checking that the cited passage supports the particular claim.

## 4. Results from the 10-question development set

| Metric | Initial | First refinement | Latest run |
| --- | ---: | ---: | ---: |
| Evidence sufficient | 8/10 | 9/10 | **9/10** |
| Faithfulness judge passes (count of questions) | 7/10 | 7/10 | **9/10** |
| Faithfulness among generated answers | 7/8 | 7/9 | **9/9** |
| Evidence-insufficient fallback | 2/10 | 1/10 | **1/10** |

These figures describe iterative tests of the **same 10 questions**, so they are **development-set** outcomes, not unbiased held-out performance. The latest run has 9 generated answers with `llm_faithful=True`; q010 had insufficient evidence after retry and returned a fallback. All **23 citation indices** in the latest run were valid. A separate human-assisted review of those 23 citation-to-passage mappings marked **20 Pass and 3 Unclear** (plus one N/A row for q010). The human labels are a preliminary textual-support review, not veterinary expert validation. In particular, `Unclear` flags source-scope or attribution concerns rather than an automatically confirmed error.

Earlier offline retrieval experiments on 10 source-derived questions yielded Hit@3 = **0.80**, Hit@10 = **0.90**, MRR@10 = **0.6958**. An LLM relevance evaluation yielded Precision@3 = **0.7667**, nDCG@3 = **0.9198**, evidence sufficiency = **0.80**. These are **earlier offline measurements**, not recalculated latest-run metrics; do not conflate them with the online post-refinement evidence rate.

### Examples and failure analysis

- **q004, temporary puppy milk replacer:** The original answer added an unrelated discussion of tube-feeding risk; the judge rejected that unsupported extra claim. Generation instructions were tightened to answer directly and avoid unnecessary procedures. The latest answer passed.
- **q009, eye emergency:** An older handbook suggested a potentially dangerous home procedure when veterinary care is delayed, while a newer Merck passage prioritized immediate veterinary treatment. Early answers were rejected as contradictory to the older source. Generation was constrained to non-invasive first aid and prompt professional care; faithfulness rules were refined to distinguish declining unsafe procedures from inventing factual claims. The latest run passed, but **source faithfulness alone cannot certify safety**.
- **q001 / q008, disease-specific treatment:** Prompts were strengthened to prevent extending treatments for one diagnosis to unrelated conditions and to cite the passage that actually supports each claim. q008 still merits clinical review because a historical passage provides disease-specific antibiotic choices and duration.
- **q010, ambiguous steroid question:** The target Merck chunk was not retrieved even after expanded search; the system returned an insufficient-evidence fallback. The question does not identify the underlying disease, which makes retrieval and safe answering harder.

## 5. Refinements made during evaluation

1. **Retrieval guard:** Assess both relevance and whether evidence actually answers the question; if not, expand top K and reassess once. Keep the insufficient-evidence fallback rather than guessing.
2. **Generation prompt:** Require evidence grounding, preserve clinical context, distinguish disease causes, avoid unsupported doses/procedures, minimize unrelated medical claims, use precise claim-level citations, and prioritize non-invasive emergency assistance and veterinary care.
3. **Faithfulness guard:** Evaluate factual support and **specific citation attribution**; separate genuine contradictions from safety-oriented refusal of risky at-home procedures. Do not let a safety exception excuse fabricated medical facts.
4. **Citation checking:** Extract numbered citations, including comma-separated forms, map each to the returned passage, then manually assess whether each **specific cited claim** is supported.
5. **Debugging and audit:** For test runs only, optionally log raw generated answers, retrieval judgments, selected passages, and faithfulness decisions to `runtime/rag_evaluation.jsonl` (enabled by `ENABLE_RAG_EVAL_LOGGING=true`), making it possible to inspect answers that were replaced by fallbacks. Treat these logs as potentially sensitive and avoid enabling raw-question logging for public production use without suitable privacy controls.

## 6. Remaining limitations / next steps

- This set has only 10 questions, several of which were used to tune prompts. Create a separate, unseen holdout set for stronger evaluation.
- `claim_supported` is a **manual preliminary assessment** of textual support, not a clinical safety review. Review unclear citations and have a qualified veterinarian assess high-risk outputs before deployment.
- Improve source provenance (human-readable Merck article title/URL rather than IDs such as `merck_0108`) and source freshness; older veterinary books can conflict with contemporary recommendations.
- Consider a separate explicit clinical safety policy/check independent of citation faithfulness. A source-supported answer can still be harmful.
- Retrieval retry is bounded to one expanded search; faithfulness failures currently fall back rather than regenerate. Future work could attempt a limited regeneration followed by a fresh guard check, but **this is not implemented**.

## Evaluation Evidence

- [Offline retrieval evaluation](../evidence/rag_evaluation/offline_retrieval.png)
- [LLM-as-a-judge evaluation](../evidence/rag_evaluation/offline_judge.png)
- [Online RAG safeguards](../evidence/rag_evaluation/online_guard.png)
- [Cloud Run monitoring dashboard](../evidence/rag_evaluation/cloud_run_metrics.png)
- [Structured RAG logging](../evidence/MS3_rag_structured_logging.png)

Evaluation scripts and machine-readable results are
available in `evaluation/` and `evaluation/results/`.