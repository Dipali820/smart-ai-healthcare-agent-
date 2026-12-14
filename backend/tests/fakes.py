"""Deterministic test doubles: hashing embedder, scripted LLM and a tiny PDF writer."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Callable

from langchain_core.embeddings import Embeddings
from pydantic import BaseModel

from app.agents.llm import LLMError
from app.utils.text import content_words


class HashingEmbedder(Embeddings):
    """Bag-of-words hashing embedder: similar vocabulary -> high cosine similarity."""

    device = "cpu"

    def __init__(self, dims: int = 256) -> None:
        self.dims = dims
        self.calls = 0

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dims
        for word in content_words(text):
            index = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dims
            vector[index] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeLLM:
    """Scripted :class:`app.agents.llm.LLMClient`.

    ``responses`` maps a schema class name to either an instance, a list of
    instances (consumed in order), a callable ``(system, user) -> instance``,
    or an exception to raise.
    """

    name = "fake-llm"

    def __init__(self, responses: dict[str, Any] | None = None) -> None:
        self.responses = responses or {}
        self.calls: list[tuple[str, str]] = []

    def generate_structured(self, schema: type[BaseModel], system: str, user: str) -> BaseModel:
        self.calls.append((schema.__name__, user))
        response = self.responses.get(schema.__name__)
        if response is None:
            raise LLMError(f"No scripted response for {schema.__name__}")
        if isinstance(response, Exception):
            raise response
        if isinstance(response, list):
            if not response:
                raise LLMError("Scripted responses exhausted")
            response = response.pop(0)
        if isinstance(response, Callable) and not isinstance(response, BaseModel):  # type: ignore[arg-type]
            response = response(system, user)
        return response


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal, valid PDF with one text page per entry (empty string = blank page)."""
    objects: list[bytes] = []
    n_pages = len(pages)
    font_id = 3
    first_page_id = 4
    kids = " ".join(f"{first_page_id + 2 * i} 0 R" for i in range(n_pages))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        page_id = first_page_id + 2 * i
        content_id = page_id + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode()
        )
        lines = []
        words = text.split()
        line = ""
        for word in words:
            if len(line) + len(word) > 90:
                lines.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        if line:
            lines.append(line)
        ops = "BT /F1 10 Tf 40 760 Td 13 TL " + " ".join(f"({_escape(ln)}) Tj T*" for ln in lines) + " ET"
        stream = ops.encode("latin-1", "replace") if lines else b""
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)
