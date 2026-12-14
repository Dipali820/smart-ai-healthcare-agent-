"""Measure CPU, RAM and latency of the main pipeline stages on this machine.

Usage (project root):
    python scripts/benchmark_resources.py [--queries 20] [--batch-sizes 8 32 64]

It never modifies the main knowledge base: ingestion is benchmarked in a
temporary ChromaDB directory. Results are printed and written to
data/processed/benchmark_report.json together with the hardware description.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import threading
import time
from pathlib import Path

import psutil

import _bootstrap  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
QUERIES = [
    "What is the DASH eating plan?",
    "How does sodium affect blood pressure?",
    "What are the risk factors for type 2 diabetes?",
    "How do antiviral drugs help with the flu?",
    "What foods are high in potassium?",
]


class CpuSampler:
    """Samples process CPU% in a background thread while a block runs."""

    def __init__(self, interval: float = 0.2) -> None:
        self.process = psutil.Process()
        self.interval = interval
        self.samples: list[float] = []
        self._stop = threading.Event()

    def __enter__(self) -> "CpuSampler":
        self.process.cpu_percent(None)
        times = self.process.cpu_times()
        self._cpu_start = times.user + times.system
        self._wall_start = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.samples.append(self.process.cpu_percent(None))

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        times = self.process.cpu_times()
        wall = max(time.perf_counter() - self._wall_start, 1e-9)
        self._mean = (times.user + times.system - self._cpu_start) / wall * 100

    @property
    def summary(self) -> dict[str, float]:
        """Mean CPU% from CPU-time delta (100% = one core); max from periodic samples."""
        return {
            "mean_cpu_percent": round(self._mean, 1),
            "max_cpu_percent": round(max(self.samples), 1) if self.samples else round(self._mean, 1),
        }


def rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / 1024 / 1024, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 32, 64])
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "benchmark_report.json")
    args = parser.parse_args()

    from app.config.settings import get_settings
    from app.container import build_container
    from app.rag.embeddings import SentenceTransformerEmbeddings
    from app.rag.ingestion import IngestionService
    from app.rag.vector_store import VectorStore
    from app.utils.logging_config import configure_logging
    from app.utils.monitoring import ResourceMonitor, hardware_info, summarize

    settings = get_settings()
    configure_logging("WARNING")
    report: dict[str, object] = {"hardware": hardware_info(), "baseline_rss_mb": rss_mb()}

    # 1. Model load
    embedder = SentenceTransformerEmbeddings(
        settings.embedding_model_name, settings.embedding_device,
        settings.embedding_batch_size, settings.embedding_num_threads,
    )
    start = time.perf_counter()
    with CpuSampler() as cpu:
        embedder.warm_up()
    report["model_load"] = {
        "seconds": round(time.perf_counter() - start, 2),
        "device": embedder.device,
        "rss_after_mb": rss_mb(),
        **cpu.summary,
    }

    # 2. Embedding throughput per batch size
    sample = [f"Healthy eating with fruits, vegetables and whole grains helps blood pressure. #{i}" for i in range(256)]
    throughput = []
    for batch in args.batch_sizes:
        embedder.batch_size = batch
        start = time.perf_counter()
        with CpuSampler() as cpu:
            embedder.embed_documents(sample)
        seconds = time.perf_counter() - start
        throughput.append({"batch_size": batch, "texts": len(sample), "texts_per_second": round(len(sample) / seconds, 1),
                           "rss_mb": rss_mb(), **cpu.summary})
    embedder.batch_size = settings.embedding_batch_size
    report["embedding_throughput"] = throughput

    # 3. Ingestion into a temporary store
    pdfs = sorted(settings.documents_dir.glob("*.pdf"))
    if pdfs:
        with tempfile.TemporaryDirectory() as tmp:
            store = VectorStore(Path(tmp), "benchmark")
            service = IngestionService(settings, embedder, store, ResourceMonitor())
            start = time.perf_counter()
            with CpuSampler() as cpu:
                results = service.ingest_directory()
            seconds = time.perf_counter() - start
            report["ingestion"] = {
                "documents": len(results),
                "pages": sum(r.pages for r in results),
                "chunks": sum(r.chunks for r in results),
                "seconds": round(seconds, 2),
                "embedding_seconds": round(sum(r.embedding_ms for r in results) / 1000, 2),
                "chunks_per_second": round(sum(r.chunks for r in results) / seconds, 1) if seconds else None,
                "rss_after_mb": rss_mb(),
                **cpu.summary,
            }
    else:
        report["ingestion"] = "skipped: no PDFs in DOCUMENTS_DIR"

    # 4. Retrieval and end-to-end chat on the main knowledge base
    container = build_container(settings, embedder=embedder)
    if container.store.count():
        retrieval, chat = [], []
        with CpuSampler() as cpu:
            for i in range(args.queries):
                query = QUERIES[i % len(QUERIES)] + ("" if i < len(QUERIES) else f" ({i})")
                start = time.perf_counter()
                container.search.search([query])
                retrieval.append((time.perf_counter() - start) * 1000)
                chat.append(container.chat(query).total_ms)
        report["retrieval_latency"] = summarize(retrieval)
        report["chat_latency"] = summarize(chat)
        report["chat_llm"] = container.llm.name if container.llm else "extractive (no LLM calls)"
        report["query_cpu"] = cpu.summary
        report["agent_latency"] = {k: v for k, v in container.monitor.latency_stats().items() if k.startswith("agent.")}
    else:
        report["retrieval_latency"] = "skipped: knowledge base empty"

    report["final_rss_mb"] = rss_mb()
    report["peak_rss_mb"] = ResourceMonitor().snapshot()["process_peak_rss_mb"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
