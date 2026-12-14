"""CLI for managing the knowledge base.

Examples (from the project root, with the backend virtualenv active):
    python scripts/ingest_documents.py                      # ingest data/medical_documents
    python scripts/ingest_documents.py --files a.pdf b.pdf  # ingest specific files
    python scripts/ingest_documents.py --list
    python scripts/ingest_documents.py --delete <document_id>
    python scripts/ingest_documents.py --reset              # wipe the collection first
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from app.config.settings import get_settings
from app.rag.embeddings import SentenceTransformerEmbeddings
from app.rag.ingestion import IngestionService
from app.rag.vector_store import VectorStore
from app.utils.logging_config import configure_logging
from app.utils.monitoring import ResourceMonitor, Stopwatch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, help="Directory of PDFs (default: DOCUMENTS_DIR)")
    parser.add_argument("--files", nargs="*", type=Path, help="Specific PDF files")
    parser.add_argument("--list", action="store_true", help="List stored documents")
    parser.add_argument("--delete", metavar="DOCUMENT_ID", help="Delete a document")
    parser.add_argument("--reset", action="store_true", help="Delete all stored chunks first")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)
    store = VectorStore(settings.chroma_persist_dir, settings.chroma_collection)

    if args.list:
        print(json.dumps(store.list_documents(), indent=2))
        return 0
    if args.delete:
        deleted = store.delete_document(args.delete)
        print(f"Deleted {deleted} chunks")
        return 0 if deleted else 1
    if args.reset:
        store.reset()
        print("Collection reset")

    monitor = ResourceMonitor()
    embedder = SentenceTransformerEmbeddings(
        settings.embedding_model_name, settings.embedding_device,
        settings.embedding_batch_size, settings.embedding_num_threads,
    )
    service = IngestionService(settings, embedder, store, monitor)
    watch = Stopwatch()
    if args.files:
        manifest = service.load_manifest(args.files[0].parent)
        results = [service.ingest_bytes(p.read_bytes(), p.name, manifest.get(p.name)) for p in args.files]
    else:
        results = service.ingest_directory(args.dir)

    for item in results:
        print(
            f"{item.status:9} {item.source:45} chunks={item.chunks:4} pages={item.pages:3} "
            f"flagged={item.flagged_segments} {item.duration_ms:8.0f} ms {item.error or ''}"
        )
    print(f"Total chunks in store: {store.count()} | elapsed {watch.elapsed_ms:.0f} ms")
    print(f"Resources: {monitor.snapshot()}")
    return 0 if all(r.status != "failed" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
