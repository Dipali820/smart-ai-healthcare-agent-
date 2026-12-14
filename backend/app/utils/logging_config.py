"""Privacy-conscious logging.

Rules enforced here:
* User queries and generated answers are never logged verbatim; callers log
  ``fingerprint(text)`` (a short hash + length) instead.
* A redaction filter masks e-mails, phone numbers and long digit sequences in
  any log message as a second line of defence.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sys

_REDACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    (re.compile(r"(?:\+?\d[\s-]?){10,}"), "[PHONE]"),
    (re.compile(r"\b\d{6,}\b"), "[NUMBER]"),
]


def redact(text: str) -> str:
    """Mask common personal identifiers in ``text``."""
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


def fingerprint(text: str) -> str:
    """Return a non-reversible fingerprint suitable for correlating log lines."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"sha256:{digest} len={len(text)}"


class RedactionFilter(logging.Filter):
    """Logging filter that redacts personal identifiers from every record."""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: D102
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - malformed record args
            return True
        record.msg = redact(message)
        record.args = None
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging once with the redaction filter attached."""
    root = logging.getLogger()
    if getattr(root, "_healthcare_configured", False):
        root.setLevel(level.upper())
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    )
    handler.addFilter(RedactionFilter())
    root.handlers = [handler]
    root.setLevel(level.upper())
    # Silence noisy third-party loggers that may echo document content.
    for noisy in ("pypdf", "httpx", "httpx2", "huggingface_hub", "chromadb", "sentence_transformers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    root._healthcare_configured = True  # type: ignore[attr-defined]


def get_logger(name: str) -> logging.Logger:
    """Return a module logger."""
    return logging.getLogger(name)
