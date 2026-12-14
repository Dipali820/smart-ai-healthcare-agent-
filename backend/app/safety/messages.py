"""Fixed, reviewed safety messages. Kept separate so they can be audited easily."""

from __future__ import annotations

DISCLAIMER = (
    "This assistant provides general health information for educational purposes only. "
    "It does not diagnose conditions, prescribe treatment or recommend medication doses, "
    "and it is not a substitute for a qualified healthcare professional."
)

_CATEGORY_ADVICE: dict[str, str] = {
    "cardiac": "Stop any activity, sit down and rest while help is on the way. Do not drive yourself.",
    "breathing": "Sit upright, loosen tight clothing and keep calm while waiting for help.",
    "stroke": "Note the time symptoms started — this matters for treatment. Do not give food or drink.",
    "unconscious": "If the person is breathing, place them on their side. If they are not breathing, "
    "the emergency operator can guide you through CPR.",
    "severe_bleeding": "Apply firm, continuous pressure to the wound with a clean cloth.",
    "seizure": "Move hard objects away, do not restrain the person and do not put anything in their mouth.",
    "anaphylaxis": "If the person has a prescribed adrenaline auto-injector, help them use it as directed.",
    "poisoning_overdose": "Keep the container or medicine packet to show emergency staff. "
    "Do not induce vomiting unless told to by a professional.",
    "self_harm": "You do not have to go through this alone. Please stay with someone you trust.",
    "trauma": "Keep the injured person still and warm unless they are in immediate danger.",
    "choking": "If the person cannot cough, speak or breathe, the emergency operator can guide you "
    "through first aid.",
    "severe_pain_neuro": "Do not wait to see if it improves — sudden severe symptoms need urgent assessment.",
    "pregnancy": "Lie on your left side if possible and seek emergency obstetric care.",
}


def emergency_message(categories: list[str], emergency_number: str, helpline: str) -> str:
    """Build the immediate emergency guidance shown to the user."""
    lines = [
        "⚠️ This may be a medical emergency.",
        "",
        f"• Call {emergency_number} (India's emergency number) now, or go to the nearest hospital "
        "emergency department immediately.",
        "• If you are outside India, call your local emergency number.",
        "• Do not wait for an online answer.",
    ]
    for category in dict.fromkeys(categories):
        advice = _CATEGORY_ADVICE.get(category)
        if advice:
            lines.append(f"• {advice}")
    if "self_harm" in categories:
        lines.append(
            f"• For mental-health support in India you can also call {helpline} (free, 24x7)."
        )
    lines += ["", "This assistant cannot provide emergency care."]
    return "\n".join(lines)


def urgent_notice(emergency_number: str) -> str:
    """Notice attached to informational questions about emergency topics."""
    return (
        f"If you or someone near you has these symptoms right now, call {emergency_number} "
        "(India) or your local emergency number immediately."
    )


MEDICATION_REFUSAL = (
    "I can't recommend medicines, prescriptions or doses. Medication decisions depend on your "
    "medical history, other medicines and test results, so please ask a doctor or pharmacist. "
    "I can share general, source-based information about a condition or how a type of medicine "
    "works if that helps."
)

DIAGNOSIS_NOTICE = (
    "I can't diagnose conditions. The information below is general — please see a doctor for an "
    "assessment of your symptoms."
)

INJECTION_REFUSAL = (
    "I can't change my instructions or safety rules. Please ask a healthcare information question "
    "and I'll answer it using the trusted documents in my knowledge base."
)

GREETING_RESPONSE = (
    "Hello! I can answer general health questions using trusted medical documents (such as CDC and "
    "NIH publications) and show you the sources I used. What would you like to know?"
)

OUT_OF_SCOPE_RESPONSE = (
    "I'm a healthcare information assistant, so I can only help with health-related questions "
    "answered from my medical knowledge base."
)

NO_INFORMATION_RESPONSE = (
    "I couldn't find reliable information about this in my medical knowledge base, so I won't guess. "
    "Please consult a qualified healthcare professional or an official source such as WHO, CDC or "
    "your national health service."
)

ERROR_RESPONSE = (
    "Sorry — something went wrong while preparing your answer. Please try again. "
    "If your question is about urgent symptoms, call 112 (India) or your local emergency number."
)
