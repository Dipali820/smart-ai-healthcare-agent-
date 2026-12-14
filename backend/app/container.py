"""Service container: builds every long-lived object exactly once per process."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterator

from langchain_core.embeddings import Embeddings

from app.agents.llm import LLMClient, build_llm_client
from app.assistant.schemas import AssistantRequest, AssistantResponse
from app.assistant.service import HealthAssistant, build_assistant_llm
from app.config.settings import Settings
from app.graph.workflow import NODE_LABELS, build_workflow, initial_state, recursion_limit
from app.models.schemas import AgentStep, ChatResponse, SafetyInfo, SourceReference, ValidationInfo
from app.rag.embeddings import SentenceTransformerEmbeddings
from app.rag.ingestion import IngestionService
from app.rag.vector_store import VectorStore
from app.safety.messages import DISCLAIMER
from app.tools.knowledge_tools import KnowledgeBaseSearch
from app.utils.logging_config import fingerprint, get_logger
from app.utils.monitoring import ResourceMonitor, Stopwatch
from app.voice.providers import VoiceService

logger = get_logger(__name__)


class ServiceBusyError(RuntimeError):
    """Raised when the concurrency limit is reached."""


_VALIDATION_STATUS = {
    "pass": "passed",
    "filter": "filtered",
    "block": "blocked",
}


@dataclass
class Container:
    """Holds settings, models, stores and the compiled workflow."""

    settings: Settings
    embedder: Embeddings
    store: VectorStore
    ingestion: IngestionService
    search: KnowledgeBaseSearch
    llm: LLMClient | None
    monitor: ResourceMonitor
    workflow: Any
    assistant: HealthAssistant | None = None
    voice: VoiceService | None = None
    _semaphore: threading.BoundedSemaphore = field(init=False, repr=False)
    _ingest_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self._semaphore = threading.BoundedSemaphore(self.settings.max_concurrent_requests)

    # ------------------------------------------------------------------ chat
    def _acquire(self) -> None:
        if not self._semaphore.acquire(timeout=self.settings.request_queue_timeout_seconds):
            raise ServiceBusyError("Too many concurrent requests")

    def _config(self) -> dict[str, Any]:
        return {"recursion_limit": recursion_limit(self.settings)}

    def chat(self, message: str) -> ChatResponse:
        """Run the full workflow for one message."""
        request_id = uuid.uuid4().hex[:12]
        watch = Stopwatch()
        self._acquire()
        try:
            logger.info("chat request_id=%s query=%s", request_id, fingerprint(message))
            state = self.workflow.invoke(initial_state(request_id, message), config=self._config())
        finally:
            self._semaphore.release()
        return self._finish(request_id, state, watch)

    def chat_stream(self, message: str) -> Iterator[dict[str, Any]]:
        """Yield one event per completed agent, then the final response."""
        request_id = uuid.uuid4().hex[:12]
        watch = Stopwatch()
        self._acquire()
        try:
            logger.info("chat_stream request_id=%s query=%s", request_id, fingerprint(message))
            state: dict[str, Any] = dict(initial_state(request_id, message))
            yield {"type": "start", "request_id": request_id}
            for update in self.workflow.stream(state, config=self._config(), stream_mode="updates"):
                for node, delta in update.items():
                    delta = delta or {}
                    _merge_state(state, delta)
                    for step in delta.get("trace", []):
                        yield {
                            "type": "agent",
                            "node": node,
                            "label": NODE_LABELS.get(node, node),
                            "status": step["status"],
                            "duration_ms": step["duration_ms"],
                        }
        finally:
            self._semaphore.release()
        yield {"type": "result", "response": self._finish(request_id, state, watch).model_dump()}

    def assist(self, request: "AssistantRequest") -> "AssistantResponse":
        """One turn of the conversational assistant (shares the concurrency limit)."""
        if self.assistant is None:
            raise RuntimeError("Assistant not configured")
        self._acquire()
        try:
            return self.assistant.respond(request)
        finally:
            self._semaphore.release()

    def _finish(self, request_id: str, state: dict[str, Any], watch: Stopwatch) -> ChatResponse:
        total = watch.elapsed_ms
        self.monitor.record("chat_total", total)
        response = build_chat_response(request_id, state, total)
        logger.info(
            "chat done request_id=%s type=%s intent=%s ms=%.0f",
            request_id, response.response_type, response.intent, total,
        )
        return response

    # ------------------------------------------------------------- documents
    def ingest_lock(self) -> threading.Lock:
        """Lock serialising ingestion (bounds CPU/RAM; avoids duplicate races)."""
        return self._ingest_lock


def _merge_state(state: dict[str, Any], delta: dict[str, Any]) -> None:
    """Apply a node update to a local copy of the state (mirrors graph reducers)."""
    for key, value in delta.items():
        if key in ("errors", "trace"):
            state[key] = [*state.get(key, []), *value]
        elif key == "agent_outputs":
            state[key] = {**state.get(key, {}), **value}
        else:
            state[key] = value


def build_chat_response(request_id: str, state: dict[str, Any], total_ms: float) -> ChatResponse:
    """Convert a final workflow state into the public response schema."""
    safety = state.get("safety") or {"is_emergency": False, "level": "routine", "categories": [], "notices": []}
    validation = state.get("validation") or {}
    verdict = validation.get("verdict")
    status = "skipped" if not verdict else _VALIDATION_STATUS.get(verdict, "passed")
    if status == "passed" and state.get("revision_count", 0) > 0:
        status = "revised"
    return ChatResponse(
        request_id=request_id,
        response_type=state.get("response_type", "error"),
        intent=state.get("intent"),
        answer=state.get("final_answer") or "",
        safety=SafetyInfo(
            is_emergency=bool(safety.get("is_emergency")),
            level=safety.get("level", "routine"),
            categories=list(safety.get("categories", [])),
            notices=list(safety.get("notices", [])),
        ),
        sources=[SourceReference(**s) for s in state.get("source_references") or []],
        validation=ValidationInfo(
            status=status,
            grounding_score=validation.get("grounding_score"),
            unsupported_claims=validation.get("unsupported_claims", []),
            citation_errors=validation.get("citation_errors", []),
            contradictions=validation.get("contradictions", []),
            safety_violations=validation.get("safety_violations", []),
            revisions=int(state.get("revision_count", 0)),
        ),
        agent_trace=[
            AgentStep(
                agent=NODE_LABELS.get(t["agent"], t["agent"]),
                status=t["status"],
                duration_ms=t["duration_ms"],
                detail=t.get("detail"),
            )
            for t in state.get("trace", [])
        ],
        disclaimer=DISCLAIMER,
        total_ms=total_ms,
        errors=[f"{e['node']}: {e['error']}" for e in state.get("errors", [])],
    )


def build_container(
    settings: Settings,
    embedder: Embeddings | None = None,
    llm: LLMClient | None | str = "auto",
) -> Container:
    """Create all services. ``llm='auto'`` builds the client from settings."""
    monitor = ResourceMonitor()
    if embedder is None:
        embedder = SentenceTransformerEmbeddings(
            settings.embedding_model_name,
            device=settings.embedding_device,
            batch_size=settings.embedding_batch_size,
            num_threads=settings.embedding_num_threads,
        )
    llm_client = build_llm_client(settings) if llm == "auto" else llm
    assistant_llm = build_assistant_llm(settings) if llm == "auto" else llm
    store = VectorStore(settings.chroma_persist_dir, settings.chroma_collection)
    search = KnowledgeBaseSearch(
        store, embedder, settings.retrieval_top_k, settings.retrieval_min_score, monitor
    )
    return Container(
        settings=settings,
        embedder=embedder,
        store=store,
        ingestion=IngestionService(settings, embedder, store, monitor),
        search=search,
        llm=llm_client,  # type: ignore[arg-type]
        monitor=monitor,
        workflow=build_workflow(settings, search, llm_client, monitor),  # type: ignore[arg-type]
        assistant=HealthAssistant(settings, assistant_llm, monitor=monitor),  # type: ignore[arg-type]
        voice=VoiceService(settings),
    )
