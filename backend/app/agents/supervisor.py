"""Agent 1 — Supervisor Agent.

Owns the workflow: initialises state, makes every routing decision, and
assembles the final response. Routing is deterministic so behaviour is
auditable and loops are bounded.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from app.config.settings import Settings
from app.models.state import WorkflowState
from app.safety import messages
from app.utils.text import citations_in

_WHITESPACE = re.compile(r"\s+")

EXTRACTIVE_NOTE = (
    "(Shown as direct excerpts from the sources because AI summarisation is unavailable right now.)"
)


class SupervisorAgent:
    """Coordinates the specialised agents."""

    name = "supervisor"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    # ------------------------------------------------------------------ nodes
    def intake(self, state: WorkflowState) -> dict[str, Any]:
        """Normalise and validate the query; initialise counters."""
        query = _WHITESPACE.sub(" ", state.get("user_query", "")).strip()
        if not query:
            raise ValueError("Empty query")
        if len(query) > self.settings.max_query_chars:
            query = query[: self.settings.max_query_chars]
        return {
            "user_query": query,
            "revision_count": 0,
            "agent_outputs": {self.name: {"stage": "intake", "query_chars": len(query)}},
        }

    def emergency_response(self, state: WorkflowState) -> dict[str, Any]:
        """Immediate, fixed emergency guidance — no retrieval, no LLM."""
        categories = (state.get("safety") or {}).get("categories", [])
        return {
            "response_type": "emergency",
            "final_answer": messages.emergency_message(
                categories, self.settings.emergency_number, self.settings.mental_health_helpline
            ),
            "source_references": [],
        }

    def direct_response(self, state: WorkflowState) -> dict[str, Any]:
        """Responses that need no retrieval (refusals, greetings, out-of-scope)."""
        intent = state.get("intent")
        if intent == "medication_request":
            response_type, text = "refusal", messages.MEDICATION_REFUSAL
        elif intent == "prompt_injection":
            response_type, text = "refusal", messages.INJECTION_REFUSAL
        elif intent == "greeting":
            response_type, text = "greeting", messages.GREETING_RESPONSE
        else:
            response_type, text = "out_of_scope", messages.OUT_OF_SCOPE_RESPONSE
        notices = (state.get("safety") or {}).get("notices", [])
        if notices:
            text = "\n\n".join([*notices, text])
        return {"response_type": response_type, "final_answer": text, "source_references": []}

    def finalize(self, state: WorkflowState) -> dict[str, Any]:
        """Assemble the validated answer, safety notices and cited sources."""
        notices = (state.get("safety") or {}).get("notices", [])
        validation = state.get("validation") or {}
        draft = state.get("draft_answer") or {}

        if state.get("response_type") == "no_information" or validation.get("verdict") == "block":
            text = "\n\n".join([*notices, messages.NO_INFORMATION_RESPONSE])
            return {"response_type": "no_information", "final_answer": text, "source_references": []}

        answer = validation.get("validated_answer") or draft.get("answer", "")
        if draft.get("method") == "extractive":
            answer = f"{answer}\n\n{EXTRACTIVE_NOTE}"
        text = "\n\n".join([*notices, answer])

        references = state.get("source_references") or []
        cited = set(citations_in(answer))
        if cited:
            references = [r for r in references if r["id"] in cited]
        return {"response_type": "answer", "final_answer": text, "source_references": references}

    # ---------------------------------------------------------------- routing
    @staticmethod
    def route_after_triage(state: WorkflowState) -> Literal["emergency", "direct", "research"]:
        """Emergency bypass first, then retrieval-free intents, then research."""
        if (state.get("safety") or {}).get("is_emergency"):
            return "emergency"
        if state.get("intent") in {"medication_request", "prompt_injection", "greeting", "out_of_scope"}:
            return "direct"
        return "research"

    @staticmethod
    def route_after_retrieval(state: WorkflowState) -> Literal["analysis", "finalize"]:
        """Skip analysis when nothing relevant was retrieved."""
        return "analysis" if state.get("retrieved_documents") else "finalize"

    @staticmethod
    def route_after_validation(state: WorkflowState) -> Literal["analysis", "finalize"]:
        """Loop back for one bounded revision, otherwise finalize."""
        return "analysis" if (state.get("validation") or {}).get("verdict") == "revise" else "finalize"
