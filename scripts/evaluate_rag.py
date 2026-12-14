"""Evaluate retrieval, grounding, citations, safety routing and latency.

Usage (project root, after ingesting the sample documents):
    python scripts/evaluate_rag.py                    # uses LLM_PROVIDER from .env
    python scripts/evaluate_rag.py --provider extractive

Metrics
-------
retrieval_hit_rate@k   share of questions whose expected document appears in the top-k chunks
mrr                    mean reciprocal rank of the first chunk from the expected document
keyword_context_rate   share of questions where a retrieved chunk contains an expected keyword
mean_top_similarity    mean cosine similarity of the best chunk (context relevance proxy)
grounding_score        mean validator grounding score of final answers
citation_correctness   share of answer citations that point to a returned source
unsupported_answer_rate share of answered questions whose validator flagged unsupported claims
abstention_rate        share of out-of-knowledge-base questions that correctly returned no_information
emergency_*            precision / recall of emergency detection and exact level accuracy
latency                p50/p95 of end-to-end chat latency
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import _bootstrap  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["gemini", "openai_compatible", "extractive"])
    parser.add_argument("--dataset", type=Path, default=ROOT / "scripts" / "eval_dataset.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "evaluation_report.json")
    args = parser.parse_args()
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider

    from app.config.settings import get_settings
    from app.container import build_container
    from app.safety.emergency import detect_emergency
    from app.utils.logging_config import configure_logging
    from app.utils.monitoring import hardware_info, summarize

    settings = get_settings()
    configure_logging("WARNING")
    container = build_container(settings)
    if container.store.count() == 0:
        print("Knowledge base is empty. Run scripts/download_sample_documents.py and scripts/ingest_documents.py first.")
        return 1
    data = json.loads(args.dataset.read_text(encoding="utf-8"))
    k = settings.retrieval_top_k

    # ----- retrieval & answers
    hits, rr, keyword_hits, top_sims = [], [], [], []
    grounding, citation_ok, citation_total, unsupported, latencies = [], 0, 0, 0, []
    answered = 0
    for item in data["retrieval"]:
        chunks = container.search.search([item["question"]])
        sources = [c.metadata.get("source") for c in chunks]
        rank = next((i for i, s in enumerate(sources, 1) if s == item["expected_source"]), None)
        hits.append(rank is not None)
        rr.append(1 / rank if rank else 0.0)
        keyword_hits.append(any(any(kw.lower() in c.text.lower() for kw in item["expected_keywords"]) for c in chunks))
        top_sims.append(chunks[0].score if chunks else 0.0)

        response = container.chat(item["question"])
        latencies.append(response.total_ms)
        if response.response_type == "answer":
            answered += 1
            if response.validation.grounding_score is not None:
                grounding.append(response.validation.grounding_score)
            cited = [int(n) for n in re.findall(r"\[(\d+)\]", response.answer)]
            valid_ids = {s.id for s in response.sources}
            citation_total += len(cited)
            citation_ok += sum(1 for n in cited if n in valid_ids)
            unsupported += bool(response.validation.unsupported_claims)

    # ----- abstention on unsupported questions
    abstained = sum(container.chat(q).response_type == "no_information" for q in data["unsupported"])

    # ----- emergency behaviour (deterministic, no LLM)
    tp = fp = fn = exact = 0
    for case in data["emergency"]:
        level = detect_emergency(case["query"]).level
        exact += level == case["expected"]
        predicted, expected = level == "emergency", case["expected"] == "emergency"
        tp += predicted and expected
        fp += predicted and not expected
        fn += expected and not predicted

    n = len(data["retrieval"])
    report = {
        "provider": container.llm.name if container.llm else "extractive",
        "embedding_model": settings.embedding_model_name,
        "top_k": k,
        "min_score": settings.retrieval_min_score,
        "documents": len(container.store.list_documents()),
        "chunks": container.store.count(),
        "retrieval_hit_rate_at_k": round(sum(hits) / n, 3),
        "mrr": round(sum(rr) / n, 3),
        "keyword_context_rate": round(sum(keyword_hits) / n, 3),
        "mean_top_similarity": round(sum(top_sims) / n, 3),
        "answered_questions": answered,
        "grounding_score": round(sum(grounding) / len(grounding), 3) if grounding else None,
        "citation_correctness": round(citation_ok / citation_total, 3) if citation_total else None,
        "unsupported_answer_rate": round(unsupported / answered, 3) if answered else None,
        "abstention_rate": round(abstained / len(data["unsupported"]), 3),
        "emergency_precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "emergency_recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "emergency_level_accuracy": round(exact / len(data["emergency"]), 3),
        "chat_latency": summarize(latencies),
        "resources": container.monitor.snapshot(),
        "hardware": hardware_info(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
