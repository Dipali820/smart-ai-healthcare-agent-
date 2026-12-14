"""Download the public-domain sample documents listed in data/medical_documents/sources.json.

The PDFs are U.S. Government works (CDC / NIH) and are not bundled in the repository.
Only files whose response starts with the %PDF signature are saved.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "medical_documents"


def fetch_pdf(client: httpx.Client, url: str, attempts: int = 4) -> bytes:
    """Download a PDF with retries; some government sites intermittently answer 403/429."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = client.get(url)
            response.raise_for_status()
            if not response.content.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")
            return response.content
        except (httpx.HTTPError, ValueError) as exc:
            last_error = exc
            time.sleep(2 * (attempt + 1))
    raise last_error  # type: ignore[misc]


def main() -> int:
    manifest = json.loads((DOCS_DIR / "sources.json").read_text(encoding="utf-8"))
    failures = 0
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        for entry in manifest["documents"]:
            target = DOCS_DIR / entry["filename"]
            if target.exists():
                print(f"exists   {target.name}")
                continue
            try:
                content = fetch_pdf(client, entry["url"])
                target.write_bytes(content)
                print(f"saved    {target.name} ({len(content) // 1024} KB)")
            except (httpx.HTTPError, ValueError) as exc:
                failures += 1
                print(f"FAILED   {target.name}: {exc}", file=sys.stderr)
                print(f"         Download it manually in a browser from {entry['url']}\n"
                      f"         and save it as {target}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
