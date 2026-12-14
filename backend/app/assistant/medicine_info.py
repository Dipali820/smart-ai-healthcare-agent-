"""Medicine facts from the FDA drug-label database (openFDA, free, no API key).

Used to attach authoritative label text (purpose, uses, warnings) to medicines
the assistant mentions. Indian brand names are not in openFDA, so lookups use
the generic name, with a few UK/India -> US name mappings.
"""

from __future__ import annotations

import re
import threading
from urllib.parse import quote_plus
from concurrent.futures import ThreadPoolExecutor

import httpx

from app.assistant.schemas import MedicineFacts
from app.utils.logging_config import get_logger

logger = get_logger(__name__)

OPENFDA_URL = "https://api.fda.gov/drug/label.json"

# International / Indian generic name -> US label name.
_SYNONYMS = {
    "paracetamol": "acetaminophen",
    "salbutamol": "albuterol",
    "levocetirizine": "levocetirizine dihydrochloride",
    "oral rehydration salts": "",
    "ors": "",
}
_MAX_CHARS = 350


def _clean(values: list[str] | None) -> str | None:
    if not values:
        return None
    text = re.sub(r"\s+", " ", " ".join(values)).strip()
    # Labels often start with the section heading, e.g. "Purpose Pain reliever".
    text = re.sub(r"^(purpose|uses|warnings|do not use|indications and usage)\s*", "", text, flags=re.I)
    if len(text) > _MAX_CHARS:
        text = text[:_MAX_CHARS].rsplit(" ", 1)[0] + "…"
    return text or None


class MedicineInfoService:
    """Thread-safe, cached openFDA label lookups."""

    def __init__(self, enabled: bool = True, timeout: float = 4.0) -> None:
        self.enabled = enabled
        self.timeout = timeout
        self._cache: dict[str, MedicineFacts | None] = {}
        self._lock = threading.Lock()

    def lookup(self, name: str) -> MedicineFacts | None:
        key = name.strip().lower()
        key = _SYNONYMS.get(key, key)
        if not self.enabled or not key or not re.fullmatch(r"[a-z0-9 \-]{2,60}", key):
            return None
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        facts = self._fetch(key)
        with self._lock:
            self._cache[key] = facts
        return facts

    def lookup_many(self, names: list[str]) -> list[MedicineFacts | None]:
        if not names:
            return []
        with ThreadPoolExecutor(max_workers=min(4, len(names))) as pool:
            return list(pool.map(self.lookup, names))

    def _fetch(self, generic: str) -> MedicineFacts | None:
        query = f'openfda.generic_name:"{generic}"'
        try:
            res = httpx.get(OPENFDA_URL, params={"search": query, "limit": 1}, timeout=self.timeout)
            if res.status_code != 200:
                return None
            results = res.json().get("results") or []
        except (httpx.HTTPError, ValueError) as exc:
            logger.info("openFDA lookup failed: %s", type(exc).__name__)
            return None
        if not results:
            return None
        label = results[0]
        facts = MedicineFacts(
            purpose=_clean(label.get("purpose")),
            uses=_clean(label.get("indications_and_usage")),
            warnings=_clean(label.get("warnings") or label.get("boxed_warning")),
            do_not_use=_clean(label.get("do_not_use") or label.get("contraindications")),
            source_url=f"https://dailymed.nlm.nih.gov/dailymed/search.cfm?query={quote_plus(generic)}",
        )
        return facts if (facts.purpose or facts.uses or facts.warnings) else None
