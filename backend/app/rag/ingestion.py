"""Document ingestion pipeline: PDF → clean text → chunks → embeddings → ChromaDB."""

from __future__ import annotations

import gc
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config.settings import Settings
from app.models.schemas import IngestionItem
from app.rag.pdf_loader import PDFLoadError, iter_page_batches, open_pdf, read_title
from app.rag.vector_store import VectorStore
from app.safety.guardrails import sanitize_document_text
from app.utils.logging_config import get_logger
from app.utils.monitoring import ResourceMonitor, Stopwatch

logger = get_logger(__name__)

MANIFEST_NAME = "sources.json"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]")


def safe_filename(name: str) -> str:
    """Strip any path components and unusual characters from an uploaded file name."""
    base = Path(name).name or "document.pdf"
    cleaned = _SAFE_NAME.sub("_", base).strip() or "document.pdf"
    return cleaned[:120]


def sha256_bytes(data: bytes) -> str:
    """Hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


class IngestionService:
    """Ingests PDFs into the vector store with duplicate detection and safe updates."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embeddings,
        store: VectorStore,
        monitor: ResourceMonitor | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.monitor = monitor
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        )

    # ----------------------------------------------------------------- public
    def load_manifest(self, directory: Path | None = None) -> dict[str, dict[str, Any]]:
        """Read optional ``sources.json`` with title/publisher/url per file name."""
        path = (directory or self.settings.documents_dir) / MANIFEST_NAME
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return {entry["filename"]: entry for entry in data.get("documents", [])}
        except (json.JSONDecodeError, KeyError, TypeError):
            logger.warning("Ignoring malformed manifest %s", path.name)
            return {}

    def ingest_directory(self, directory: Path | None = None) -> list[IngestionItem]:
        """Ingest every PDF in ``directory`` (non-recursive), sequentially to bound RAM/CPU."""
        directory = directory or self.settings.documents_dir
        manifest = self.load_manifest(directory)
        results = []
        for path in sorted(directory.glob("*.pdf")):
            results.append(self.ingest_bytes(path.read_bytes(), path.name, manifest.get(path.name)))
        return results

    def ingest_bytes(
        self, data: bytes, filename: str, source_meta: dict[str, Any] | None = None
    ) -> IngestionItem:
        """Ingest one PDF given its raw bytes."""
        watch = Stopwatch()
        source = safe_filename(filename)
        content_hash = sha256_bytes(data)
        document_id = content_hash[:16]

        if self.store.find_by_hash(content_hash):
            return IngestionItem(
                source=source, document_id=document_id, status="duplicate", duration_ms=watch.elapsed_ms
            )

        try:
            reader = open_pdf(data)
        except PDFLoadError as exc:
            logger.warning("Failed to open %s: %s", source, exc)
            return IngestionItem(
                source=source, document_id=None, status="failed", error=str(exc), duration_ms=watch.elapsed_ms
            )

        previous_ids = self.store.find_by_source(source)
        meta = source_meta or {}
        base_meta = {
            "document_id": document_id,
            "content_hash": content_hash,
            "source": source,
            "title": str(meta.get("title") or read_title(reader, Path(source).stem.replace("_", " "))),
            "publisher": str(meta.get("publisher") or ""),
            "url": str(meta.get("url") or ""),
            "license": str(meta.get("license") or ""),
            "total_pages": len(reader.pages),
            "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

        chunk_total = flagged_total = 0
        embed_ms = 0.0
        try:
            for batch in iter_page_batches(reader, self.settings.pdf_page_batch_size):
                ids, texts, metas = [], [], []
                for page in batch:
                    text, flagged = sanitize_document_text(page.text)
                    flagged_total += flagged
                    for index, chunk in enumerate(self.splitter.split_text(text)):
                        if len(chunk) < self.settings.min_chunk_chars:
                            continue
                        ids.append(f"{document_id}-p{page.page_number}-c{index}")
                        texts.append(chunk)
                        metas.append({**base_meta, "page": page.page_number, "chunk_index": index})
                if not texts:
                    continue
                embed_watch = Stopwatch()
                vectors = self.embedder.embed_documents(texts)
                embed_ms += embed_watch.elapsed_ms
                self.store.add_chunks(ids, texts, vectors, metas)
                chunk_total += len(texts)
                del ids, texts, metas, vectors
        except Exception as exc:  # roll back a partially written document
            self.store.delete_document(document_id)
            logger.exception("Ingestion failed for %s", source)
            return IngestionItem(
                source=source,
                document_id=None,
                status="failed",
                error=f"Ingestion error: {type(exc).__name__}",
                duration_ms=watch.elapsed_ms,
            )
        finally:
            del reader
            gc.collect()

        if chunk_total == 0:
            return IngestionItem(
                source=source,
                document_id=None,
                status="empty",
                pages=int(base_meta["total_pages"]),
                error="No extractable text (the PDF may be scanned images)",
                duration_ms=watch.elapsed_ms,
            )

        # Safe update: remove the old version only after the new one is stored.
        for old_id in previous_ids:
            if old_id != document_id:
                self.store.delete_document(old_id)

        if self.monitor:
            self.monitor.record("ingestion", watch.elapsed_ms)
            self.monitor.record("embedding_batch", embed_ms)
        status = "updated" if previous_ids else "ingested"
        logger.info(
            "Ingested %s: status=%s chunks=%d flagged=%d in %.0f ms",
            source, status, chunk_total, flagged_total, watch.elapsed_ms,
        )
        return IngestionItem(
            source=source,
            document_id=document_id,
            status=status,
            pages=int(base_meta["total_pages"]),
            chunks=chunk_total,
            flagged_segments=flagged_total,
            duration_ms=watch.elapsed_ms,
            embedding_ms=round(embed_ms, 2),
        )
