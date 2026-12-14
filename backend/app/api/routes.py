"""HTTP endpoints."""

from __future__ import annotations

import hmac
import json
from typing import Iterator

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, Request, UploadFile, WebSocket, status
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.assistant.schemas import AssistantRequest, AssistantResponse
from app.container import Container, ServiceBusyError
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    HealthResponse,
    IngestionItem,
    IngestionResponse,
)
from app.rag.ingestion import safe_filename
from app.voice.live import relay_live_transcription
from app.voice.providers import SpeechJob, SpeechTokenStore, VoiceError

router = APIRouter()


def get_container(request: Request) -> Container:
    """Dependency returning the process-wide service container."""
    return request.app.state.container


def require_admin(
    container: Container = Depends(get_container),
    x_admin_token: str | None = Header(default=None),
) -> None:
    """Protect document mutation endpoints when DOCUMENTS_ADMIN_TOKEN is configured."""
    expected = container.settings.documents_admin_token
    if expected is None or not expected.get_secret_value():
        return
    if not x_admin_token or not hmac.compare_digest(x_admin_token, expected.get_secret_value()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing admin token")


def _check_length(message: str, container: Container) -> None:
    if len(message) > container.settings.max_query_chars:
        raise HTTPException(
            status_code=422,
            detail=f"Message exceeds {container.settings.max_query_chars} characters",
        )


# ----------------------------------------------------------------------- health
@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(container: Container = Depends(get_container)) -> HealthResponse:
    """Liveness/readiness information (no personal data)."""
    settings = container.settings
    try:
        chunks = container.store.count()
        store_status = "ok"
    except Exception:  # pragma: no cover - storage failure
        chunks, store_status = -1, "unavailable"
    llm_ready = container.llm is not None or settings.llm_provider == "extractive"
    return HealthResponse(
        status="ok" if store_status == "ok" and llm_ready else "degraded",
        version=settings.app_version,
        llm_provider=settings.llm_provider if container.llm is not None else "extractive",
        llm_configured=container.llm is not None,
        embedding_model=settings.embedding_model_name,
        embedding_device=getattr(container.embedder, "device", None),
        vector_store={"status": store_status, "chunks": chunks},
        resources=container.monitor.snapshot(),
    )


@router.get("/api/metrics", tags=["system"])
def metrics(container: Container = Depends(get_container)) -> dict:
    """Latency statistics and current resource usage."""
    return {"resources": container.monitor.snapshot(), "latency": container.monitor.latency_stats()}


# ------------------------------------------------------------------------- chat
@router.post("/api/chat", response_model=ChatResponse, tags=["chat"])
def chat(payload: ChatRequest, container: Container = Depends(get_container)) -> ChatResponse:
    """Answer a healthcare question through the multi-agent workflow."""
    _check_length(payload.message, container)
    try:
        return container.chat(payload.message)
    except ServiceBusyError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.post("/api/chat/stream", tags=["chat"])
def chat_stream(payload: ChatRequest, container: Container = Depends(get_container)) -> StreamingResponse:
    """Same as ``/api/chat`` but streams agent progress as NDJSON events."""
    _check_length(payload.message, container)

    def events() -> Iterator[str]:
        try:
            for event in container.chat_stream(payload.message):
                yield json.dumps(event) + "\n"
        except ServiceBusyError:
            yield json.dumps({"type": "error", "detail": "Server busy, please retry"}) + "\n"
        except Exception:  # pragma: no cover - surfaced to the client as an event
            yield json.dumps({"type": "error", "detail": "Internal error"}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


_speech_tokens = SpeechTokenStore()


# ---------------------------------------------------------------- assistant
@router.post("/api/assistant", response_model=AssistantResponse, tags=["assistant"])
def assistant(payload: AssistantRequest, container: Container = Depends(get_container)) -> AssistantResponse:
    """Conversational health assistant: asks follow-up questions, then gives an assessment,
    home remedies, common OTC medicines and when to see a doctor. Send the whole conversation each turn."""
    _check_length(payload.messages[-1].content, container)
    try:
        response = container.assist(payload)
    except ServiceBusyError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    voice = container.voice
    if payload.speak and voice and voice.tts_provider != "browser" and response.reply:
        # Start speech synthesis now, so audio is already coming when the browser asks for it.
        text = response.reply
        job = SpeechJob(lambda: voice.open_speech_stream(text), voice.tts_media_type)
        response.audio_url = f"/api/voice/stream/{_speech_tokens.put(job)}"
    return response


# -------------------------------------------------------------------- voice
class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


@router.post("/api/voice/speak/prepare", tags=["voice"])
def speak_prepare(payload: SpeakRequest, container: Container = Depends(get_container)) -> dict:
    """Start speech synthesis right away and return a short-lived URL to use as an <audio> src.
    Audio starts playing in ~1-2 s instead of after the whole reply is synthesised."""
    voice = container.voice
    if not voice or voice.tts_provider == "browser":
        raise HTTPException(status_code=502, detail="No server text-to-speech provider configured")
    text = payload.text
    job = SpeechJob(lambda: voice.open_speech_stream(text), voice.tts_media_type)
    return {"url": f"/api/voice/stream/{_speech_tokens.put(job)}"}


@router.get("/api/voice/stream/{token}", tags=["voice"])
def speak_stream(token: str) -> StreamingResponse:
    """Stream the audio for a token from /api/voice/speak/prepare (repeatable until it expires)."""
    job = _speech_tokens.get(token) if len(token) <= 64 else None
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown or expired speech token")
    if not job.wait_first_chunk(timeout=20):
        raise HTTPException(status_code=502, detail="Speech synthesis failed")
    return StreamingResponse(job.read(), media_type=job.media_type, headers={"Cache-Control": "no-store"})


@router.websocket("/api/voice/live")
async def voice_live(ws: WebSocket) -> None:
    """Live speech-to-text while the caller is talking (relayed to Deepgram)."""
    container: Container = ws.app.state.container
    origin = ws.headers.get("origin")
    if origin and origin not in container.settings.cors_origin_list:
        await ws.close(code=1008)  # only our own frontend may use the server's Deepgram key
        return
    await relay_live_transcription(ws, container.settings)


@router.get("/api/voice/config", tags=["voice"])
def voice_config(container: Container = Depends(get_container)) -> dict:
    """Which speech providers the server offers ("browser" = use the browser's built-in speech)."""
    voice = container.voice
    return {
        "stt": voice.stt_provider if voice else "browser",
        "tts": voice.tts_provider if voice else "browser",
        "assistant_ready": bool(container.assistant and container.assistant.llm),
        "live_stt": bool(voice and voice.stt_provider == "deepgram"),
        "agent_name": container.settings.assistant_name,
        "hospital_name": container.settings.hospital_name or None,
    }


@router.post("/api/voice/transcribe", tags=["voice"])
async def transcribe(audio: UploadFile = File(...), container: Container = Depends(get_container)) -> dict:
    """Speech-to-text for a recorded clip (webm/ogg/mp4/wav)."""
    max_bytes = container.settings.max_audio_mb * 1024 * 1024
    data = await audio.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail="Audio clip too large")
    if not data:
        raise HTTPException(status_code=400, detail="Empty audio")
    content_type = (audio.content_type or "audio/webm").split(";")[0]
    try:
        text = await run_in_threadpool(container.voice.transcribe, data, content_type)  # type: ignore[union-attr]
    except VoiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"text": text}


@router.post("/api/voice/speak", tags=["voice"])
def speak(payload: SpeakRequest, container: Container = Depends(get_container)) -> Response:
    """Text-to-speech; returns MP3 audio."""
    try:
        audio = container.voice.synthesize(payload.text)  # type: ignore[union-attr]
    except VoiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    media_type = container.voice.tts_media_type  # type: ignore[union-attr]
    return Response(content=audio, media_type=media_type, headers={"Cache-Control": "no-store"})


# -------------------------------------------------------------------- documents
@router.get("/api/documents", response_model=DocumentListResponse, tags=["documents"])
def list_documents(container: Container = Depends(get_container)) -> DocumentListResponse:
    """List documents in the knowledge base."""
    docs = [DocumentInfo(**d) for d in container.store.list_documents()]
    return DocumentListResponse(
        documents=docs, total_documents=len(docs), total_chunks=sum(d.chunks for d in docs)
    )


@router.post(
    "/api/documents/ingest",
    response_model=IngestionResponse,
    tags=["documents"],
    dependencies=[Depends(require_admin)],
)
async def ingest_documents(
    container: Container = Depends(get_container),
    files: list[UploadFile] | None = File(default=None, description="PDF files to ingest"),
    from_directory: bool = Query(False, description="Ingest every PDF in DOCUMENTS_DIR"),
) -> IngestionResponse:
    """Upload PDFs (multipart) and/or ingest the configured documents directory."""
    if not files and not from_directory:
        raise HTTPException(status_code=400, detail="Provide PDF files or set from_directory=true")

    max_bytes = container.settings.max_upload_mb * 1024 * 1024
    uploads: list[tuple[str, bytes | None, str | None]] = []
    for upload in files or []:
        name = safe_filename(upload.filename or "document.pdf")
        if not name.lower().endswith(".pdf"):
            uploads.append((name, None, "Only .pdf files are accepted"))
            continue
        data = await upload.read(max_bytes + 1)
        if len(data) > max_bytes:
            uploads.append((name, None, f"File exceeds {container.settings.max_upload_mb} MB"))
            continue
        uploads.append((name, data, None))

    def work() -> list[IngestionItem]:
        results: list[IngestionItem] = []
        with container.ingest_lock():
            for name, data, error in uploads:
                if error or data is None:
                    results.append(IngestionItem(source=name, document_id=None, status="failed", error=error))
                else:
                    results.append(container.ingestion.ingest_bytes(data, name))
            if from_directory:
                results.extend(container.ingestion.ingest_directory())
        return results

    return IngestionResponse(results=await run_in_threadpool(work))


@router.delete(
    "/api/documents/{document_id}",
    response_model=DeleteResponse,
    tags=["documents"],
    dependencies=[Depends(require_admin)],
)
def delete_document(document_id: str, container: Container = Depends(get_container)) -> DeleteResponse:
    """Delete a document and all its chunks."""
    if not document_id.isalnum() or len(document_id) > 64:
        raise HTTPException(status_code=422, detail="Invalid document id")
    with container.ingest_lock():
        deleted = container.store.delete_document(document_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found")
    return DeleteResponse(document_id=document_id, deleted_chunks=deleted)
