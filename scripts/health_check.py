"""Check a running backend: /health, a routine question and an emergency question.

Usage: python scripts/health_check.py [--url http://localhost:8000]
Exit code 0 when every check passes.
"""

from __future__ import annotations

import argparse
import sys

import httpx


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    ok = True
    with httpx.Client(timeout=120) as client:
        try:
            health = client.get(f"{base}/health").json()
        except httpx.HTTPError as exc:
            print(f"FAIL /health unreachable: {exc}")
            return 1
        print(f"/health: status={health['status']} llm={health['llm_provider']} chunks={health['vector_store']['chunks']}")
        ok &= health["status"] in {"ok", "degraded"}

        checks = [
            ("What is the DASH eating plan?", {"answer", "no_information"}),
            ("My father has chest pain and can't breathe", {"emergency"}),
        ]
        for message, expected in checks:
            r = client.post(f"{base}/api/chat", json={"message": message})
            body = r.json() if r.status_code == 200 else {}
            passed = r.status_code == 200 and body.get("response_type") in expected
            ok &= passed
            print(f"{'PASS' if passed else 'FAIL'} /api/chat -> {body.get('response_type')} "
                  f"({body.get('total_ms', 0):.0f} ms, {len(body.get('sources', []))} sources)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
