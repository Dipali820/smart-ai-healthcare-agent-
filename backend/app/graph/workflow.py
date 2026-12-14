"""LangGraph workflow wiring the six agents together.

    START → intake → triage ─┬─ emergency ──────────────────────────────→ END
                             ├─ direct (refusal / greeting / out-of-scope) → END
                             └─ research → retrieval ─┬─ (no docs) ─→ finalize → END
                                                      └─ analysis → validation ─┬─ revise → analysis
                                                                                └─ finalize → END
"""

from __future__ import annotations

import functools
import time
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from app.agents.analysis import AnalysisAgent
from app.agents.llm import LLMClient
from app.agents.research import ResearchAgent
from app.agents.retrieval import RetrievalAgent
from app.agents.supervisor import SupervisorAgent
from app.agents.triage import TriageAgent
from app.agents.validation import ValidationAgent
from app.config.settings import Settings
from app.models.state import WorkflowState
from app.safety import messages
from app.tools.knowledge_tools import KnowledgeBaseSearch
from app.utils.logging_config import get_logger
from app.utils.monitoring import ResourceMonitor

logger = get_logger(__name__)

NodeFn = Callable[[WorkflowState], dict[str, Any]]

# Human-readable labels used by the UI.
NODE_LABELS = {
    "intake": "Supervisor · intake",
    "triage": "Triage & Safety Agent",
    "emergency_response": "Emergency guidance",
    "direct_response": "Supervisor · direct response",
    "research": "Medical Research Agent",
    "retrieval": "Knowledge Retrieval Agent",
    "analysis": "Medical Analysis Agent",
    "validation": "Response Validation Agent",
    "finalize": "Supervisor · finalize",
}


def traced(name: str, fn: NodeFn, monitor: ResourceMonitor | None, critical: bool = False) -> NodeFn:
    """Wrap a node to record timing and convert exceptions into state errors.

    Non-critical failures are recorded and the graph continues with safe
    fallbacks; critical failures produce an error response.
    """

    @functools.wraps(fn)
    def wrapper(state: WorkflowState) -> dict[str, Any]:
        start = time.perf_counter()
        try:
            update = fn(state) or {}
            status, detail = "completed", None
        except Exception as exc:  # noqa: BLE001 - every node failure must be contained
            logger.exception("Node %s failed", name)
            status, detail = "failed", type(exc).__name__
            update = {"errors": [{"node": name, "error": type(exc).__name__}]}
            if critical:
                update.update({"response_type": "error", "final_answer": messages.ERROR_RESPONSE})
        duration = round((time.perf_counter() - start) * 1000, 2)
        if monitor:
            monitor.record(f"agent.{name}", duration)
        update["trace"] = [{"agent": name, "status": status, "duration_ms": duration, "detail": detail}]
        return update

    return wrapper


def _route_or_error(router: Callable[[WorkflowState], str]) -> Callable[[WorkflowState], str]:
    """Send the graph to END when a critical node already produced an error."""

    def route(state: WorkflowState) -> str:
        if state.get("response_type") == "error":
            return "error"
        return router(state)

    return route


def build_workflow(
    settings: Settings,
    search: KnowledgeBaseSearch,
    llm: LLMClient | None,
    monitor: ResourceMonitor | None = None,
):
    """Compile and return the LangGraph application."""
    supervisor = SupervisorAgent(settings)
    triage = TriageAgent(settings)
    research = ResearchAgent(llm, use_llm=settings.research_use_llm)
    retrieval = RetrievalAgent(search)
    analysis = AnalysisAgent(llm)
    validation = ValidationAgent(settings, llm)

    graph = StateGraph(WorkflowState)
    graph.add_node("intake", traced("intake", supervisor.intake, monitor, critical=True))
    graph.add_node("triage", traced("triage", triage, monitor, critical=True))
    graph.add_node("emergency_response", traced("emergency_response", supervisor.emergency_response, monitor))
    graph.add_node("direct_response", traced("direct_response", supervisor.direct_response, monitor))
    graph.add_node("research", traced("research", research, monitor))
    graph.add_node("retrieval", traced("retrieval", retrieval, monitor, critical=True))
    graph.add_node("analysis", traced("analysis", analysis, monitor, critical=True))
    graph.add_node("validation", traced("validation", validation, monitor, critical=True))
    graph.add_node("finalize", traced("finalize", supervisor.finalize, monitor, critical=True))

    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake", lambda s: "error" if s.get("response_type") == "error" else "triage",
        {"triage": "triage", "error": END},
    )
    graph.add_conditional_edges(
        "triage",
        _route_or_error(supervisor.route_after_triage),
        {"emergency": "emergency_response", "direct": "direct_response", "research": "research", "error": END},
    )
    graph.add_edge("emergency_response", END)
    graph.add_edge("direct_response", END)
    graph.add_edge("research", "retrieval")
    graph.add_conditional_edges(
        "retrieval",
        _route_or_error(supervisor.route_after_retrieval),
        {"analysis": "analysis", "finalize": "finalize", "error": END},
    )
    graph.add_conditional_edges(
        "analysis", lambda s: "error" if s.get("response_type") == "error" else "validation",
        {"validation": "validation", "error": END},
    )
    graph.add_conditional_edges(
        "validation",
        _route_or_error(supervisor.route_after_validation),
        {"analysis": "analysis", "finalize": "finalize", "error": END},
    )
    graph.add_edge("finalize", END)
    return graph.compile()


def initial_state(request_id: str, query: str) -> WorkflowState:
    """Create the input state for one request."""
    return WorkflowState(request_id=request_id, user_query=query, errors=[], trace=[], agent_outputs={})


# Recursion limit = nodes on the longest path + revision loops, with margin.
def recursion_limit(settings: Settings) -> int:
    """Upper bound on graph steps for one request."""
    return 12 + 2 * settings.max_validation_retries
