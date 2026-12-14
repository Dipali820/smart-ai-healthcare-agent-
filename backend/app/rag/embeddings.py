"""Sentence-Transformers embeddings exposed through the LangChain interface.

The model is loaded once per process (``lru_cache``) and reused by ingestion
and retrieval. Query embeddings are memoised so repeated questions do not pay
for a second forward pass.
"""

from __future__ import annotations

import threading
from functools import lru_cache

from langchain_core.embeddings import Embeddings

from app.utils.logging_config import get_logger
from app.utils.monitoring import Stopwatch

logger = get_logger(__name__)


def resolve_device(preference: str) -> str:
    """Choose the torch device.

    ``auto`` selects CUDA when present and otherwise the CPU. Apple MPS is only
    used when explicitly requested: for small embedding models the transfer
    overhead usually outweighs the speed-up.
    """
    if preference != "auto":
        return preference
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:  # pragma: no cover
        pass
    return "cpu"


@lru_cache(maxsize=2)
def _load_model(model_name: str, device: str, num_threads: int):
    """Load (once) and return a SentenceTransformer model."""
    import torch
    from sentence_transformers import SentenceTransformer

    if num_threads > 0:
        torch.set_num_threads(num_threads)
    watch = Stopwatch()
    model = SentenceTransformer(model_name, device=device)
    logger.info("Loaded embedding model %s on %s in %.0f ms", model_name, device, watch.elapsed_ms)
    return model


class SentenceTransformerEmbeddings(Embeddings):
    """LangChain-compatible embeddings backed by a cached SentenceTransformer."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        batch_size: int = 32,
        num_threads: int = 0,
        query_cache_size: int = 256,
    ) -> None:
        self.model_name = model_name
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.num_threads = num_threads
        self._lock = threading.Lock()
        self._cached_query = lru_cache(maxsize=query_cache_size)(self._embed_query_uncached)

    @property
    def model(self):
        """The underlying SentenceTransformer (loaded lazily)."""
        return _load_model(self.model_name, self.device, self.num_threads)

    def warm_up(self) -> None:
        """Load the model eagerly (used at API startup)."""
        _ = self.model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed many texts in batches; vectors are L2-normalised."""
        if not texts:
            return []
        with self._lock:  # torch inference is not guaranteed thread-safe
            vectors = self.model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return vectors.tolist()

    def _embed_query_uncached(self, text: str) -> tuple[float, ...]:
        return tuple(self.embed_documents([text])[0])

    def embed_query(self, text: str) -> list[float]:
        """Embed one query, memoised by exact text."""
        return list(self._cached_query(text))
