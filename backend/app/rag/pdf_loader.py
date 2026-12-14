"""PDF text extraction with cleaning and robust error handling."""

from __future__ import annotations

import io
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from pypdf import PdfReader
from pypdf.errors import PdfReadError

logging.getLogger("pypdf").setLevel(logging.ERROR)


class PDFLoadError(Exception):
    """Raised when a PDF cannot be opened or parsed."""


class EmptyDocumentError(PDFLoadError):
    """Raised when a PDF contains no extractable text (e.g. scanned images)."""


@dataclass(frozen=True)
class PageText:
    """Cleaned text of one PDF page (1-based page number)."""

    page_number: int
    text: str


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_PAGE_NUMBER_LINE = re.compile(r"^[ \t]*(page[ \t]*)?\d{1,4}[ \t]*(\n|$)", re.IGNORECASE | re.MULTILINE)
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalise unicode, re-join hyphenated words and drop page-number lines."""
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_CHARS.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _PAGE_NUMBER_LINE.sub("", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def open_pdf(source: Path | bytes) -> PdfReader:
    """Open a PDF from a path or bytes, raising :class:`PDFLoadError` on failure."""
    try:
        if isinstance(source, bytes):
            if not source.startswith(b"%PDF"):
                raise PDFLoadError("File is not a PDF (missing %PDF header)")
            reader = PdfReader(io.BytesIO(source), strict=False)
        else:
            with open(source, "rb") as handle:
                if handle.read(4) != b"%PDF":
                    raise PDFLoadError("File is not a PDF (missing %PDF header)")
            reader = PdfReader(str(source), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise PDFLoadError("PDF is encrypted")
        _ = len(reader.pages)  # forces the page tree to be parsed
        return reader
    except PDFLoadError:
        raise
    except (PdfReadError, OSError, ValueError, KeyError, TypeError) as exc:
        raise PDFLoadError(f"Corrupted or unreadable PDF: {type(exc).__name__}") from exc


def iter_pages(reader: PdfReader) -> Iterator[PageText]:
    """Yield cleaned text page by page so large PDFs are never fully in memory as text."""
    for index, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:  # pypdf can raise many types on malformed pages
            raw = ""
        cleaned = clean_text(raw)
        if cleaned:
            yield PageText(index, cleaned)


def iter_page_batches(reader: PdfReader, batch_size: int) -> Iterator[list[PageText]]:
    """Group :func:`iter_pages` output into batches of ``batch_size`` pages."""
    batch: list[PageText] = []
    for page in iter_pages(reader):
        batch.append(page)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def read_title(reader: PdfReader, fallback: str) -> str:
    """Best-effort document title from PDF metadata."""
    try:
        title = (reader.metadata.title if reader.metadata else None) or ""
    except Exception:
        title = ""
    title = title.strip()
    return title if len(title) > 3 else fallback
