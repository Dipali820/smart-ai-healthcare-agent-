"""Typed shared state for the LangGraph workflow."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

ResponseType = Literal[
    "answer",
    "emergency",
    "refusal",
    "no_information",
    "out_of_scope",
    "greeting",
    "error",
]

Intent = Literal[
    "emergency",
    "medical_information",
    "diagnosis_request",
    "medication_request",
    "prompt_injection",
    "greeting",
    "out_of_scope",
]


def merge_dicts(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    """Reducer that merges per-agent output dictionaries."""
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class WorkflowState(TypedDict, total=False):
    """State shared by every node in the graph.

    Lists annotated with ``operator.add`` and the ``agent_outputs`` dict are
    accumulated across nodes; every other key is overwritten by the node that
    returns it.
    """

    request_id: str
    user_query: str
    intent: Intent
    safety: dict[str, Any]
    research_plan: dict[str, Any]
    retrieved_documents: list[dict[str, Any]]
    source_references: list[dict[str, Any]]
    agent_outputs: Annotated[dict[str, Any], merge_dicts]
    draft_answer: dict[str, Any]
    validation: dict[str, Any]
    revision_count: int
    final_answer: str
    response_type: ResponseType
    errors: Annotated[list[dict[str, Any]], operator.add]
    trace: Annotated[list[dict[str, Any]], operator.add]
