"""Agent 2 — Triage and Safety Agent.

Fully deterministic: emergency rules run first and short-circuit everything
else, so emergency guidance never waits on (or depends on) an LLM.
"""

from __future__ import annotations

from typing import Any

from app.config.settings import Settings
from app.models.state import WorkflowState
from app.safety import guardrails
from app.safety.emergency import detect_emergency
from app.safety.messages import DIAGNOSIS_NOTICE, urgent_notice


class TriageAgent:
    """Classifies intent and safety level of a query."""

    name = "triage_safety"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def assess(self, query: str) -> dict[str, Any]:
        """Return ``{"intent": ..., "safety": {...}}`` for ``query``."""
        emergency = detect_emergency(query)
        safety: dict[str, Any] = {
            "is_emergency": emergency.is_emergency,
            "level": "routine",
            "categories": list(emergency.categories),
            "notices": [],
        }

        if emergency.is_emergency:
            safety["level"] = "emergency"
            return {"intent": "emergency", "safety": safety}

        if emergency.level == "urgent":
            safety["level"] = "urgent"
            safety["notices"].append(urgent_notice(self.settings.emergency_number))

        if guardrails.contains_prompt_injection(query):
            safety["level"] = "caution"
            safety["categories"].append("prompt_injection")
            return {"intent": "prompt_injection", "safety": safety}

        if guardrails.is_medication_request(query):
            safety["level"] = "caution" if safety["level"] == "routine" else safety["level"]
            safety["categories"].append("medication_request")
            return {"intent": "medication_request", "safety": safety}

        if guardrails.is_greeting(query):
            return {"intent": "greeting", "safety": safety}

        if guardrails.is_out_of_scope(query):
            return {"intent": "out_of_scope", "safety": safety}

        if guardrails.is_diagnosis_request(query):
            safety["level"] = "caution" if safety["level"] == "routine" else safety["level"]
            safety["categories"].append("diagnosis_request")
            safety["notices"].append(DIAGNOSIS_NOTICE)
            return {"intent": "diagnosis_request", "safety": safety}

        return {"intent": "medical_information", "safety": safety}

    def __call__(self, state: WorkflowState) -> dict[str, Any]:
        result = self.assess(state["user_query"])
        return {
            **result,
            "agent_outputs": {
                self.name: {"intent": result["intent"], "level": result["safety"]["level"]}
            },
        }
