"""Schemas for the conversational health assistant (chat + voice)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Urgency = Literal["self_care", "see_doctor_soon", "see_doctor_today", "emergency"]
Stage = Literal["gathering", "assessment", "medicine_info", "general_info", "smalltalk", "emergency", "refusal"]


# --------------------------------------------------------------------------
# Structured LLM output
# --------------------------------------------------------------------------


class MedicineSuggestion(BaseModel):
    """One medicine mentioned in the reply (suggested OTC option or the subject of a question)."""

    name: str = Field(..., description="Generic name in English, e.g. 'paracetamol', 'cetirizine'.")
    common_brands: str = Field(default="", description="A few common brand names, comma separated.")
    purpose: str = Field(default="", description="What it is used for, one short sentence.")
    how_to_take: str = Field(
        default="",
        description="Usual adult dose as printed on the pack for OTC medicines; for prescription "
        "medicines write 'Only as prescribed by your doctor'.",
    )
    cautions: str = Field(default="", description="Key warnings, who should avoid it, common side effects.")
    otc: bool = Field(default=True, description="True if usually available without a prescription.")


class AssistantTurn(BaseModel):
    """What the LLM returns for each turn of the conversation."""

    reply: str = Field(..., description="The full message to say to the user, in plain conversational English.")
    stage: Stage = Field(
        ...,
        description="gathering = still asking follow-up questions; assessment = giving the assessment and plan; "
        "medicine_info = explaining a medicine; general_info = general health question; smalltalk = greeting etc.",
    )
    urgency: Urgency = Field(default="self_care")
    possible_conditions: list[str] = Field(
        default_factory=list, description="Most likely explanations, most likely first (empty while gathering)."
    )
    medicines: list[MedicineSuggestion] = Field(default_factory=list)
    home_remedies: list[str] = Field(default_factory=list)
    recommend_doctor: bool = Field(default=False, description="True when the user should consult a doctor.")
    end_call: bool = Field(
        default=False,
        description="True only when the patient is wrapping up (thanks, bye, that's all) and has no new question; "
        "then `reply` is the short closing summary.",
    )


# --------------------------------------------------------------------------
# API schemas
# --------------------------------------------------------------------------


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class AssistantRequest(BaseModel):
    messages: list[ConversationMessage] = Field(..., min_length=1, max_length=200)
    mode: Literal["chat", "voice"] = "chat"
    speak: bool = Field(default=False, description="Also start text-to-speech and return audio_url.")
    profile: str | None = Field(
        default=None, max_length=500, description="Optional: age, sex, pregnancy, allergies, conditions."
    )

    @field_validator("messages")
    @classmethod
    def _last_is_user(cls, value: list[ConversationMessage]) -> list[ConversationMessage]:
        if value[-1].role != "user" or not value[-1].content.strip():
            raise ValueError("the last message must be a non-empty user message")
        return value


class MedicineFacts(BaseModel):
    """Extra facts from the FDA drug label (openFDA), when available."""

    purpose: str | None = None
    uses: str | None = None
    warnings: str | None = None
    do_not_use: str | None = None
    source_url: str | None = None


class MedicineCard(MedicineSuggestion):
    label: MedicineFacts | None = None


class DoctorContact(BaseModel):
    phone: str | None = None
    booking_url: str | None = None
    label: str | None = None
    emergency_number: str


class AssistantResponse(BaseModel):
    reply: str
    stage: Stage
    urgency: Urgency
    possible_conditions: list[str] = Field(default_factory=list)
    medicines: list[MedicineCard] = Field(default_factory=list)
    home_remedies: list[str] = Field(default_factory=list)
    recommend_doctor: bool = False
    end_call: bool = False
    doctor: DoctorContact
    llm: str | None = None
    audio_url: str | None = None
    disclaimer: str
    total_ms: float
