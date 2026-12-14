"""Shared fixtures. No network access, API keys or model downloads are required."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config.settings import Settings
from app.container import Container, build_container
from tests.fakes import FakeLLM, HashingEmbedder, make_pdf

DASH_TEXT = (
    "The DASH eating plan is a flexible and balanced eating plan that helps create a heart-healthy eating style. "
    "The DASH eating plan is rich in fruits, vegetables, whole grains and low-fat dairy foods. "
    "Following the DASH eating plan can help lower high blood pressure. "
    "Reducing sodium in the diet can also lower blood pressure."
)
FLU_TEXT = (
    "Influenza antiviral drugs can lessen flu symptoms and shorten the time you are sick by one or two days. "
    "Antiviral drugs work best when they are started within two days of getting sick. "
    "Antiviral drugs are prescription medicines and are not sold over the counter."
)
DIABETES_TEXT = (
    "Type 2 diabetes is associated with older age, obesity, family history of diabetes and physical inactivity. "
    "Regular physical activity and a healthy weight can help prevent type 2 diabetes."
)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Isolated settings: temp ChromaDB, extractive mode, relaxed threshold for the hashing embedder."""
    docs = tmp_path / "docs"
    docs.mkdir()
    return Settings(
        _env_file=None,
        environment="test",
        llm_provider="extractive",
        google_api_key=None,
        chroma_persist_dir=tmp_path / "chroma",
        chroma_collection="test_collection",
        documents_dir=docs,
        retrieval_min_score=0.15,
        retrieval_top_k=3,
        chunk_size=300,
        chunk_overlap=40,
        preload_embedding_model=False,
        documents_admin_token=None,
    )


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


def _populate(container: Container) -> None:
    for name, text in (("dash.pdf", DASH_TEXT), ("flu.pdf", FLU_TEXT), ("diabetes.pdf", DIABETES_TEXT)):
        result = container.ingestion.ingest_bytes(make_pdf([text]), name)
        assert result.status == "ingested", result


@pytest.fixture
def container(settings: Settings, embedder: HashingEmbedder) -> Container:
    """Container in extractive mode (no LLM) with three small documents ingested."""
    c = build_container(settings, embedder=embedder, llm=None)
    _populate(c)
    return c


@pytest.fixture
def make_container(settings: Settings, embedder: HashingEmbedder):
    """Factory for containers with a specific (fake) LLM and optional overrides."""

    def factory(llm=None, populate: bool = True, **overrides) -> Container:
        s = settings.model_copy(update=overrides) if overrides else settings
        c = build_container(s, embedder=embedder, llm=llm)
        if populate:
            _populate(c)
        return c

    return factory
