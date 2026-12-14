"""Persistent ChromaDB wrapper (infrastructure, not an agent)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.utils.logging_config import get_logger

logger = get_logger(__name__)

_PAGE_SIZE = 1000


@dataclass
class RetrievedChunk:
    """A chunk returned by semantic search."""

    chunk_id: str
    text: str
    score: float  # cosine similarity in [−1, 1]; higher is better
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise for the workflow state."""
        return {"chunk_id": self.chunk_id, "text": self.text, "score": self.score, "metadata": self.metadata}


class VectorStore:
    """Thin, typed facade over a persistent Chroma collection using cosine distance."""

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self._collection_name = collection_name
        self._collection = self._get_collection()

    def _get_collection(self):
        # embedding_function=None: we always supply our own vectors.
        return self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    # ------------------------------------------------------------------ write
    def add_chunks(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Insert (or overwrite) chunks."""
        if ids:
            self._collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

    def delete_document(self, document_id: str) -> int:
        """Delete every chunk of a document; returns the number removed."""
        existing = self._collection.get(where={"document_id": document_id}, include=[])
        ids = existing["ids"]
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def reset(self) -> None:
        """Drop and recreate the collection."""
        self._client.delete_collection(self._collection_name)
        self._collection = self._get_collection()

    # ------------------------------------------------------------------- read
    def count(self) -> int:
        """Total number of stored chunks."""
        return self._collection.count()

    def find_by_hash(self, content_hash: str) -> str | None:
        """Return the document_id that has this content hash, if any."""
        result = self._collection.get(where={"content_hash": content_hash}, limit=1, include=["metadatas"])
        metas = result.get("metadatas") or []
        return str(metas[0]["document_id"]) if metas else None

    def find_by_source(self, source: str) -> list[str]:
        """Return document_ids stored under a source file name."""
        result = self._collection.get(where={"source": source}, include=["metadatas"])
        return sorted({str(m["document_id"]) for m in (result.get("metadatas") or [])})

    def list_documents(self) -> list[dict[str, Any]]:
        """Aggregate chunk metadata into one record per document (paginated reads)."""
        documents: dict[str, dict[str, Any]] = {}
        offset = 0
        while True:
            page = self._collection.get(include=["metadatas"], limit=_PAGE_SIZE, offset=offset)
            metas = page.get("metadatas") or []
            for meta in metas:
                doc_id = str(meta["document_id"])
                entry = documents.setdefault(
                    doc_id,
                    {
                        "document_id": doc_id,
                        "source": meta.get("source", ""),
                        "title": meta.get("title", meta.get("source", "")),
                        "publisher": meta.get("publisher") or None,
                        "url": meta.get("url") or None,
                        "pages": int(meta.get("total_pages", 0)),
                        "chunks": 0,
                        "ingested_at": meta.get("ingested_at"),
                    },
                )
                entry["chunks"] += 1
            if len(metas) < _PAGE_SIZE:
                break
            offset += _PAGE_SIZE
        return sorted(documents.values(), key=lambda d: d["title"].lower())

    def query(self, embedding: list[float], top_k: int, min_score: float) -> list[RetrievedChunk]:
        """Semantic search returning chunks whose cosine similarity ≥ ``min_score``."""
        if self.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        chunks: list[RetrievedChunk] = []
        for chunk_id, text, meta, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            score = round(1.0 - float(distance), 4)
            if score >= min_score:
                chunks.append(RetrievedChunk(chunk_id, text or "", score, dict(meta or {})))
        return chunks
