"""Deterministic emergency detection.

This module intentionally uses transparent pattern rules instead of an LLM:
emergency handling must be fast, predictable, auditable and must work when the
LLM provider is unavailable. Rules favour recall over precision — a false
positive costs the user one extra safety message, a false negative could cost
far more.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Each category maps to regexes evaluated against the lower-cased query.
EMERGENCY_RULES: dict[str, list[str]] = {
    "cardiac": [
        r"chest (pain|pressure|tightness|discomfort)",
        r"(pain|pressure|tightness) in (my|his|her|the) chest",
        r"crushing (pain|feeling) in",
        r"(having|had|has|is having|think .{0,20}) (a )?heart attack",
        r"cardiac arrest",
        r"heart (has )?stopped",
    ],
    "breathing": [
        r"(can'?t|cannot|can not|unable to|struggling to|hard to) breathe",
        r"(difficulty|trouble|problem) breathing",
        r"(not|stopped) breathing",
        r"gasping for (air|breath)",
        r"(lips|face|skin) (is |are |turning |turned )?blue",
        r"severe(ly)? short(ness)? of breath",
    ],
    "stroke": [
        r"face (is )?droop",
        r"drooping face",
        r"slurred speech",
        r"(speech|talking) (is )?slurred",
        r"sudden (weakness|numbness|confusion|loss of vision|vision loss)",
        r"(one|1) side of (my|his|her|the|their) (body|face)",
        r"(having|had|is having) a stroke",
    ],
    "unconscious": [
        r"unconscious",
        r"unresponsive",
        r"passed out",
        r"(won'?t|will not|can'?t|not) wake (up)?",
        r"collapsed",
    ],
    "severe_bleeding": [
        r"(severe|heavy|uncontrolled|profuse|massive) bleeding",
        r"bleeding (heavily|profusely|a lot|badly)",
        r"bleeding (that )?(won'?t|will not|does not|doesn'?t) stop",
        r"(coughing|vomiting|throwing) up blood",
        r"vomiting blood",
    ],
    "seizure": [r"seizure", r"convuls", r"having (a )?fits?\b"],
    "anaphylaxis": [
        r"throat (is )?(swelling|closing|tight)",
        r"(tongue|lips?) (is |are )?swelling",
        r"anaphyla",
        r"severe allergic reaction",
    ],
    "poisoning_overdose": [
        r"overdos",
        r"\bpoisoned\b",
        r"(swallowed|drank|ate|ingested|took) .{0,20}poison",
        r"swallowed (bleach|pills|chemicals?|detergent|battery|kerosene)",
        r"(took|taken|ate|drank) too many",
    ],
    "self_harm": [
        r"suicid",
        r"kill (my|him|her)self",
        r"end (my|his|her) life",
        r"want to die",
        r"self[- ]?harm",
        r"(hurt|harm|cut) (my|him|her)self",
        r"no reason to live",
    ],
    "trauma": [
        r"(severe|bad|major) burns?",
        r"head injury",
        r"(car|road|bike|motorcycle) accident",
        r"electrocut",
        r"drown",
        r"(gunshot|stab) wound",
        r"been (shot|stabbed)",
        r"bone (is )?(sticking|poking) out",
    ],
    "choking": [r"chok(ing|ed)"],
    "severe_pain_neuro": [
        r"worst headache",
        r"sudden severe headache",
        r"stiff neck (and|with) (a )?(high )?fever",
        r"fever (and|with) (a )?stiff neck",
    ],
    "pregnancy": [
        r"pregnan\w* .{0,30}(heavy bleeding|bleeding heavily|severe (pain|cramp)|water broke)",
    ],
}

# General mentions of emergency conditions; these add an urgent notice only.
_URGENT_TOPICS = re.compile(r"\b(heart attack|stroke|anaphylaxis|sepsis|meningitis|cardiac arrest)\b")

# Categories that always escalate, even when phrased as a general question.
ALWAYS_ESCALATE = {"self_harm"}

_INFORMATIONAL = re.compile(
    r"^(what|which|how|why|when|who|can you explain|explain|tell me about|describe|list|define)\b"
    r"|\b(symptoms|signs|causes|warning signs|risk factors|prevention|first aid) (of|for)\b"
)
_PERSONAL = re.compile(
    r"\b(i|i'm|im|i've|ive|me|my|we|our|us|he|she|his|her|him|they|them|someone|somebody|"
    r"friend|mom|mum|mother|dad|father|son|daughter|child|kid|baby|wife|husband|brother|"
    r"sister|grandma|grandpa|grandmother|grandfather|patient|right now|currently|now|help)\b"
)
_NEGATION = re.compile(r"\b(no|not|never|without|don'?t|doesn'?t|didn'?t|isn'?t|wasn'?t)\b")

_COMPILED = {
    category: [re.compile(p) for p in patterns] for category, patterns in EMERGENCY_RULES.items()
}


@dataclass
class EmergencyAssessment:
    """Outcome of :func:`detect_emergency`."""

    level: str  # "emergency" | "urgent" | "routine"
    categories: list[str] = field(default_factory=list)
    matched_phrases: list[str] = field(default_factory=list)

    @property
    def is_emergency(self) -> bool:
        """True when the workflow must bypass normal processing."""
        return self.level == "emergency"


def _is_negated(text: str, start: int) -> bool:
    """Return True if one of the three words before ``start`` is a negation."""
    preceding = text[:start].split()[-3:]
    return bool(_NEGATION.search(" ".join(preceding)))


def normalize(text: str) -> str:
    """Lower-case, unify apostrophes and collapse whitespace."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip()


def detect_emergency(query: str) -> EmergencyAssessment:
    """Classify ``query`` as emergency, urgent (informational) or routine.

    * ``emergency`` – a matched symptom described as happening to a person now,
      or any self-harm signal. The graph returns emergency guidance immediately.
    * ``urgent`` – an emergency topic asked about generally ("what are the
      signs of a stroke?"). Normal processing continues with an urgent notice.
    * ``routine`` – nothing matched.
    """
    text = normalize(query)
    categories: list[str] = []
    phrases: list[str] = []
    for category, patterns in _COMPILED.items():
        for pattern in patterns:
            match = pattern.search(text)
            if match and not _is_negated(text, match.start()):
                categories.append(category)
                phrases.append(match.group(0))
                break

    if not categories:
        topic = _URGENT_TOPICS.search(text)
        if topic:
            return EmergencyAssessment("urgent", ["emergency_topic"], [topic.group(0)])
        return EmergencyAssessment(level="routine")

    if ALWAYS_ESCALATE.intersection(categories):
        return EmergencyAssessment("emergency", categories, phrases)

    informational = bool(_INFORMATIONAL.search(text))
    personal = bool(_PERSONAL.search(text))
    if informational and not personal:
        return EmergencyAssessment("urgent", categories, phrases)
    return EmergencyAssessment("emergency", categories, phrases)
