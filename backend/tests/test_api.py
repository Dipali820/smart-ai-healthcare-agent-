"""FastAPI endpoint tests using TestClient (HTTPX transport)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.main import create_app
from tests.conftest import FLU_TEXT
from tests.fakes import make_pdf


@pytest.fixture
def client(container):
    with TestClient(create_app(container=container)) as c:
        yield c


def test_health(client) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "extractive"
    assert body["vector_store"]["chunks"] > 0
    assert "process_rss_mb" in body["resources"]


def test_chat_answer(client) -> None:
    response = client.post("/api/chat", json={"message": "What is the DASH eating plan?"})
    assert response.status_code == 200
    body = response.json()
    assert body["response_type"] == "answer"
    assert body["sources"] and body["disclaimer"]
    assert body["agent_trace"]


def test_chat_emergency(client) -> None:
    body = client.post("/api/chat", json={"message": "My mother collapsed and is not breathing"}).json()
    assert body["response_type"] == "emergency" and body["safety"]["is_emergency"]


@pytest.mark.parametrize("payload", [{}, {"message": ""}, {"message": "   "}, {"message": 123}])
def test_chat_invalid_input(client, payload) -> None:
    response = client.post("/api/chat", json=payload)
    assert response.status_code == 422
    assert "   " not in json.dumps(response.json())  # input is not echoed back


def test_chat_too_long(client) -> None:
    assert client.post("/api/chat", json={"message": "a" * 5000}).status_code == 422


def test_chat_stream(client) -> None:
    with client.stream("POST", "/api/chat/stream", json={"message": "How do antiviral drugs help with flu?"}) as r:
        assert r.status_code == 200
        events = [json.loads(line) for line in r.iter_lines() if line]
    assert events[-1]["type"] == "result"
    assert any(e["type"] == "agent" for e in events)


def test_documents_lifecycle(client) -> None:
    listing = client.get("/api/documents").json()
    assert listing["total_documents"] == 3

    upload = client.post(
        "/api/documents/ingest",
        files=[("files", ("new.pdf", make_pdf([FLU_TEXT + " Extra sentence about hand washing."]), "application/pdf"))],
    )
    assert upload.status_code == 200
    item = upload.json()["results"][0]
    assert item["status"] == "ingested"

    duplicate = client.post(
        "/api/documents/ingest",
        files=[("files", ("again.pdf", make_pdf([FLU_TEXT + " Extra sentence about hand washing."]), "application/pdf"))],
    )
    assert duplicate.json()["results"][0]["status"] == "duplicate"

    deleted = client.delete(f"/api/documents/{item['document_id']}")
    assert deleted.status_code == 200 and deleted.json()["deleted_chunks"] > 0
    assert client.delete(f"/api/documents/{item['document_id']}").status_code == 404


def test_ingest_rejects_non_pdf_and_requires_input(client) -> None:
    bad = client.post("/api/documents/ingest", files=[("files", ("notes.txt", b"hello", "text/plain"))])
    assert bad.json()["results"][0]["status"] == "failed"
    assert client.post("/api/documents/ingest").status_code == 400


def test_delete_invalid_id(client) -> None:
    assert client.delete("/api/documents/bad-id!").status_code in (404, 422)


def test_admin_token_protects_mutations(make_container) -> None:
    container = make_container(llm=None, documents_admin_token=SecretStr("s3cret"))
    with TestClient(create_app(container=container)) as c:
        assert c.delete("/api/documents/abc").status_code == 401
        assert c.delete("/api/documents/abc", headers={"X-Admin-Token": "wrong"}).status_code == 401
        assert c.delete("/api/documents/abc", headers={"X-Admin-Token": "s3cret"}).status_code == 404
        assert c.get("/api/documents").status_code == 200


def test_busy_server_returns_503(make_container) -> None:
    container = make_container(llm=None, max_concurrent_requests=1, request_queue_timeout_seconds=0)
    container._semaphore.acquire()
    with TestClient(create_app(container=container)) as c:
        assert c.post("/api/chat", json={"message": "What is DASH?"}).status_code == 503
    container._semaphore.release()


def test_metrics_endpoint(client) -> None:
    client.post("/api/chat", json={"message": "What is the DASH eating plan?"})
    body = client.get("/api/metrics").json()
    assert "chat_total" in body["latency"] and "resources" in body
