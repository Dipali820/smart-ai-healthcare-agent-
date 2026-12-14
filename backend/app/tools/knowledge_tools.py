"""Knowledge-base tools used by the research and retrieval agents.

``KnowledgeBaseSearch`` performs multi-query semantic search with relevance
thresholds and de-duplication. ``build_langchain_tool`` exposes the same
capability as a LangChain tool so it can be bound to a tool-calling LLM.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_core.tools import StructuredTool

from app.rag.vector_store import RetrievedChunk, VectorStore
from app.utils.monitoring import ResourceMonitor, Stopwatch


class KnowledgeBaseSearch:
    """Semantic search over the medical knowledge base."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Embeddings,
        top_k: int,
        min_score: float,
        monitor: ResourceMonitor | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.top_k = top_k
        self.min_score = min_score
        self.monitor = monitor

    def search(self, queries: list[str]) -> list[RetrievedChunk]:
        """Run every query, merge results by chunk id (best score wins), return top-k."""
        watch = Stopwatch()
        best: dict[str, RetrievedChunk] = {}
        for query in dict.fromkeys(q.strip() for q in queries if q and q.strip()):
            vector = self.embedder.embed_query(query)
            for chunk in self.store.query(vector, self.top_k, self.min_score):
                current = best.get(chunk.chunk_id)
                if current is None or chunk.score > current.score:
                    best[chunk.chunk_id] = chunk
        ranked = sorted(best.values(), key=lambda c: c.score, reverse=True)[: self.top_k]
        if self.monitor:
            self.monitor.record("retrieval", watch.elapsed_ms)
        return ranked


def build_langchain_tool(search: KnowledgeBaseSearch) -> StructuredTool:
    """Wrap :class:`KnowledgeBaseSearch` as a LangChain tool."""

    def search_medical_knowledge(query: str) -> list[dict]:
        """Search trusted medical documents and return relevant excerpts with sources."""
        return [
            {
                "text": c.text,
                "score": c.score,
                "title": c.metadata.get("title"),
                "page": c.metadata.get("page"),
                "publisher": c.metadata.get("publisher"),
            }
            for c in search.search([query])
        ]

    return StructuredTool.from_function(search_medical_knowledge)
