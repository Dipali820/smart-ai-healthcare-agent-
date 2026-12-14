"""Conversational health assistant: symptom check with follow-up questions,
OTC medicine suggestions, medicine information and "connect to a doctor".

Safety layers that do not depend on the LLM:
* every new user message goes through the deterministic emergency detector
  first (same rules as the RAG workflow) — emergencies never reach the LLM;
* prompt-injection attempts are refused;
* the LLM is told never to suggest prescription-only medicines.
"""

from __future__ import annotations

import re

from app.agents.llm import LLMClient, LLMError, build_llm_client
from app.assistant.medicine_info import MedicineInfoService
from app.assistant.prompts import CHAT_STYLE, VOICE_STYLE, build_user_prompt, system_prompt
from app.assistant.schemas import (
    AssistantRequest,
    AssistantResponse,
    AssistantTurn,
    DoctorContact,
    MedicineCard,
)
from app.config.settings import Settings
from app.safety.emergency import detect_emergency
from app.safety.guardrails import contains_prompt_injection
from app.safety.messages import emergency_message
from app.utils.logging_config import fingerprint, get_logger
from app.utils.monitoring import ResourceMonitor, Stopwatch

logger = get_logger(__name__)

DISCLAIMER = (
    "This is an AI assistant, not a doctor. Suggestions are general guidance, not a diagnosis or "
    "prescription. Read the medicine label, and see a doctor if symptoms are severe or don't improve."
)

NO_LLM_REPLY = (
    "The conversational assistant needs a language model, and none is configured on the server yet. "
    "Ask the administrator to set LLM_PROVIDER (for example Groq or Gemini) in the .env file."
)
LLM_FAILED_REPLY = "Sorry, I couldn't process that just now. Could you please say it again?"
INJECTION_REPLY = "I can only help with health and medical questions. What symptoms or health question can I help with?"


_CLOSING = re.compile(
    r"^(ok(ay)?|alright|fine|great|good|cool|sure|yes|yeah|got it|perfect|noted|understood|that'?s (all|it|fine|great)|"
    r"nothing( else)?|no(pe)?|no thanks|i('ll| will) do (that|it)|thank(s| you)( so much| very much| a lot| doctor)?|"
    r"(good ?)?bye|see you|take care|have a (good|nice) (day|night)|done|thats? all)"
    r"([\s,.!]+(ok(ay)?|alright|fine|thank(s| you)( so much| very much| a lot| doctor)?|(good ?)?bye|"
    r"take care|that'?s (all|it)|nothing( else)?|no|bye bye|doctor|asha|so much|very much))*[\s,.!]*$"
)


_CLOSING_WORD = re.compile(r"\b(thank|thanks|bye|that'?s (all|it)|thats all|nothing else|take care|have a (good|nice))\b")


def is_closing(text: str) -> bool:
    """True for a pure wrap-up message such as "ok thank you, bye" (no new question)."""
    t = text.lower().replace("’", "'").strip()
    if not t or len(t) > 80 or "?" in t or not _CLOSING.match(t):
        return False
    # Needs a real goodbye word: a bare "ok" / "no" is usually an answer to a question.
    return bool(_CLOSING_WORD.search(t))


def _speakable(text: str) -> str:
    """Strip markdown/list symbols so text-to-speech sounds natural."""
    text = re.sub(r"[*_#`>|]", "", text)
    text = re.sub(r"^\s*(?:[-•]|\d+[.)])\s+", "", text, flags=re.M)
    text = text.replace("⚠️", "").replace("•", "")
    return re.sub(r"\n{2,}", "\n", text).strip()


def build_assistant_llm(settings: Settings) -> LLMClient | None:
    """LLM client with assistant-specific limits (longer answers, a little more natural wording)."""
    update = {
        "llm_max_output_tokens": settings.assistant_max_output_tokens,
        "llm_temperature": max(settings.llm_temperature, 0.4),
        "llm_reasoning_effort": settings.assistant_reasoning_effort,
    }
    if settings.assistant_model:
        update["openai_compatible_model"] = settings.assistant_model
        update["gemini_model"] = settings.assistant_model
    tuned = settings.model_copy(update=update)
    return build_llm_client(tuned)


class HealthAssistant:
    """Stateless service: the client sends the conversation each turn."""

    def __init__(
        self,
        settings: Settings,
        llm: LLMClient | None,
        medicines: MedicineInfoService | None = None,
        monitor: ResourceMonitor | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.medicines = medicines or MedicineInfoService(settings.openfda_enabled, settings.openfda_timeout_seconds)
        self.monitor = monitor

    @property
    def doctor(self) -> DoctorContact:
        s = self.settings
        return DoctorContact(
            phone=s.doctor_phone or None,
            booking_url=s.doctor_booking_url or None,
            label=s.doctor_label or None,
            emergency_number=s.emergency_number,
        )

    def respond(self, request: AssistantRequest) -> AssistantResponse:
        watch = Stopwatch()
        latest = request.messages[-1].content
        logger.info("assistant turn mode=%s turns=%d query=%s", request.mode, len(request.messages), fingerprint(latest))

        # 1. Deterministic emergency check — never wait for the LLM.
        assessment = detect_emergency(latest)
        if assessment.is_emergency:
            text = emergency_message(
                assessment.categories, self.settings.emergency_number, self.settings.mental_health_helpline
            )
            if request.mode == "voice":
                text = _speakable(text)
            return self._response(
                AssistantTurn(reply=text, stage="emergency", urgency="emergency", recommend_doctor=True), watch
            )
        lookup_labels = request.mode == "chat"

        # 2. Prompt injection.
        if contains_prompt_injection(latest):
            return self._response(AssistantTurn(reply=INJECTION_REPLY, stage="refusal"), watch)

        # 3. LLM turn.
        if self.llm is None:
            return self._response(AssistantTurn(reply=NO_LLM_REPLY, stage="refusal"), watch)

        history = request.messages[-self.settings.assistant_max_turns :]
        system = system_prompt(self.settings.assistant_name, self.settings.hospital_name) + "\n\n" + (VOICE_STYLE if request.mode == "voice" else CHAT_STYLE)
        user = build_user_prompt([(m.role, m.content) for m in history], request.profile)
        try:
            turn = self.llm.generate_structured(AssistantTurn, system, user)
        except LLMError as exc:
            logger.warning("assistant LLM failed: %s", exc)
            return self._response(AssistantTurn(reply=LLM_FAILED_REPLY, stage="refusal"), watch)

        if request.mode == "voice":
            turn.reply = _speakable(turn.reply)
        # Deterministic backstop so "thank you, bye" always ends a call, even if the model forgets the flag.
        has_prior_reply = any(m.role == "assistant" for m in request.messages[:-1])
        if is_closing(latest) and has_prior_reply:
            turn.end_call = True
        if assessment.level == "urgent" and turn.urgency == "self_care":
            turn.urgency = "see_doctor_today"
        return self._response(turn, watch, lookup_labels)

    def _response(self, turn: AssistantTurn, watch: Stopwatch, lookup_labels: bool = False) -> AssistantResponse:
        cards = [MedicineCard(**m.model_dump()) for m in turn.medicines[:4]]
        # Label lookups add network time; voice calls skip them so the answer is spoken sooner.
        if cards and lookup_labels and self.medicines.enabled:
            for card, facts in zip(cards, self.medicines.lookup_many([c.name for c in cards])):
                card.label = facts
        total = watch.elapsed_ms
        if self.monitor:
            self.monitor.record("assistant_total", total)
        return AssistantResponse(
            reply=turn.reply.strip(),
            stage=turn.stage,
            urgency=turn.urgency,
            possible_conditions=turn.possible_conditions[:3],
            medicines=cards,
            home_remedies=turn.home_remedies[:6],
            recommend_doctor=turn.recommend_doctor or turn.urgency != "self_care",
            end_call=turn.end_call,
            doctor=self.doctor,
            llm=getattr(self.llm, "name", None),
            disclaimer=DISCLAIMER,
            total_ms=total,
        )
