"""Agent 4 — Knowledge Retrieval Agent.

Executes the research plan against ChromaDB, applies the relevance threshold
and converts hits into numbered source references.
"""

from __future__ import annotations

from typing import Any

from app.models.state import WorkflowState
from app.tools.knowledge_tools import KnowledgeBaseSearch

EXCERPT_CHARS = 280


def to_source_reference(index: int, chunk: dict[str, Any]) -> dict[str, Any]:
    """Build the public citation record for a retrieved chunk."""
    meta = chunk["metadata"]
    text = " ".join(chunk["text"].split())
    excerpt = text if len(text) <= EXCERPT_CHARS else text[:EXCERPT_CHARS].rsplit(" ", 1)[0] + "…"
    return {
        "id": index,
        "document_id": str(meta.get("document_id", "")),
        "chunk_id": chunk["chunk_id"],
        "title": str(meta.get("title") or meta.get("source", "Unknown document")),
        "source": str(meta.get("source", "")),
        "publisher": meta.get("publisher") or None,
        "url": meta.get("url") or None,
        "page": int(meta["page"]) if meta.get("page") is not None else None,
        "score": float(chunk["score"]),
        "excerpt": excerpt,
    }


class RetrievalAgent:
    """Runs semantic search and prepares citations."""

    name = "knowledge_retrieval"

    def __init__(self, search: KnowledgeBaseSearch) -> None:
        self.search = search

    def __call__(self, state: WorkflowState) -> dict[str, Any]:
        plan = state.get("research_plan") or {}
        queries = plan.get("search_queries") or [state["user_query"]]
        chunks = [c.to_dict() for c in self.search.search(queries)]
        references = [to_source_reference(i, c) for i, c in enumerate(chunks, start=1)]
        top_score = chunks[0]["score"] if chunks else 0.0
        update: dict[str, Any] = {
            "retrieved_documents": chunks,
            "source_references": references,
            "agent_outputs": {
                self.name: {"chunks": len(chunks), "top_score": top_score, "queries": len(queries)}
            },
        }
        if not chunks:
            update["response_type"] = "no_information"
        return update
