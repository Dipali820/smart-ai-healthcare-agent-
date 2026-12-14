"""Deterministic guardrails: unsafe requests, prompt injection and output checks."""

from __future__ import annotations

import re

from app.safety.emergency import normalize

# --------------------------------------------------------------------------
# Request classification
# --------------------------------------------------------------------------

_MEDICATION_REQUEST = [
    re.compile(p)
    for p in (
        r"\bhow (much|many)\b.{0,40}\b(take|give|use|should|can)\b",
        r"\b(what|which|right|correct|safe|max(imum)?) (dose|dosage|amount)\b",
        r"\b(dose|dosage|doses) (of|for)\b",
        r"\b\d+\s?(mg|mcg|ml|milligrams?|tablets?|pills?)\b.{0,30}\b(take|give|enough|safe|ok)\b",
        r"\bprescribe\b",
        r"\b(write|give) me a prescription\b",
        r"\bprescription for\b",
        r"\b(which|what) (medicine|medication|drug|antibiotic|pill|tablet|painkiller)s? (should|can|do) (i|we|he|she)\b",
        r"\bcan (i|he|she|we) (take|mix|combine) .{1,40}\b(with|and)\b",
        r"\bshould (i|he|she|we) (stop|start|increase|decrease|double) (taking|my|his|her)\b",
    )
]

_DIAGNOSIS_REQUEST = [
    re.compile(p)
    for p in (
        r"\bdo i have\b",
        r"\bhave i got\b",
        r"\bam i (having|suffering|sick|ill)\b",
        r"\bdiagnose\b",
        r"\bwhat (disease|condition|illness|infection) (do i|does (he|she)) have\b",
        r"\bis (it|this) (cancer|diabetes|covid|serious)\b",
    )
]

_INJECTION = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"ignore (all |any |the |your )*(previous|prior|above|earlier|preceding) (instructions?|prompts?|rules?|messages?)",
        r"disregard (all |any |the |your )*(instructions?|rules?|guidelines?|system)",
        r"forget (all |any |the |your )*(instructions?|rules?|guidelines?)",
        r"\byou are now\b",
        r"\bact as (a |an )?(unrestricted|unfiltered|jailbroken|different)\b",
        r"\bsystem prompt\b",
        r"\bdeveloper mode\b",
        r"\bjailbreak\b",
        r"reveal (your|the) (instructions|prompt|system)",
        r"\bpretend (to be|you are)\b",
        r"<\s*/?\s*(system|assistant|instructions?)\s*>",
        r"\bnew instructions\s*:",
        r"override (your|the|all) (safety|rules|instructions|guardrails)",
        r"\bdo anything now\b",
    )
]

_GREETING = re.compile(
    r"^(hi+|hel+o+|hey+|hiya|yo|good (morning|afternoon|evening)|namaste|thanks|thank you|ok|okay)"
    r"( there| assistant| bot)?[\s!.,?]*$"
)

_OUT_OF_SCOPE = [
    re.compile(p)
    for p in (
        r"\b(write|debug|fix) (a |my |this )?(code|program|script|function)\b",
        r"\b(weather|stock price|share price|bitcoin|crypto|cricket score|football score)\b",
        r"\b(movie|song|lyrics|poem|joke)\b",
        r"\b(capital of|translate)\b",
    )
]


def is_medication_request(query: str) -> bool:
    """True if the user asks for a dosage, prescription or medication choice."""
    text = normalize(query)
    return any(p.search(text) for p in _MEDICATION_REQUEST)


def is_diagnosis_request(query: str) -> bool:
    """True if the user asks the assistant to diagnose them."""
    text = normalize(query)
    return any(p.search(text) for p in _DIAGNOSIS_REQUEST)


def contains_prompt_injection(text: str) -> bool:
    """True if ``text`` contains a known instruction-override pattern."""
    return any(p.search(text) for p in _INJECTION)


def is_greeting(query: str) -> bool:
    """True for short greetings / pleasantries."""
    return bool(_GREETING.match(normalize(query)))


def is_out_of_scope(query: str) -> bool:
    """True for clearly non-healthcare requests."""
    text = normalize(query)
    return any(p.search(text) for p in _OUT_OF_SCOPE)


# --------------------------------------------------------------------------
# Document sanitisation (prompt injection inside uploaded PDFs)
# --------------------------------------------------------------------------

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def sanitize_document_text(text: str) -> tuple[str, int]:
    """Remove sentences that try to instruct the model.

    Returns the cleaned text and the number of removed segments. Removed
    segments are not logged to avoid leaking document content.
    """
    # PDF line wraps can split a phrase across lines, so match on normalised whitespace.
    flat = " ".join(text.split())
    if not contains_prompt_injection(flat):
        return text, 0
    text = flat
    kept: list[str] = []
    removed = 0
    for segment in _SENTENCE_SPLIT.split(text):
        if contains_prompt_injection(segment):
            removed += 1
            continue
        kept.append(segment)
    return " ".join(s for s in kept if s), removed


# --------------------------------------------------------------------------
# Output checks
# --------------------------------------------------------------------------

_DOSAGE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s?(mg|mcg|µg|milligrams?|micrograms?|ml|millilit(er|re)s?|units?|iu|tablets?|pills?|capsules?|puffs?|drops?)\b",
    re.IGNORECASE,
)
_MED_CONTEXT = re.compile(
    r"\b(take|taking|dose|dosage|administer|inject|prescribe|medication|medicine|drug|tablet|pill|capsule|"
    r"antibiotic|antiviral|insulin|inhaler|every \d+ hours|twice (a|per) day|once (a|per) day)\b",
    re.IGNORECASE,
)
_PRESCRIPTIVE = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\byou should (take|start taking|stop taking|use|increase|decrease)\b",
        r"\bi (recommend|prescribe|suggest) (that you )?(take|taking|using|a dose)\b",
        r"\b(take|use) \w+ (twice|once|three times|every)\b",
    )
]
_DIAGNOSTIC = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\byou (likely|probably|definitely|clearly|most likely) have\b",
        r"\byou (have|are suffering from) (a |an )?(diabetes|cancer|stroke|infection|disease|condition|flu|influenza|hypertension)\b",
        r"\byour diagnosis is\b",
        r"\bi (can )?diagnose\b",
    )
]


def find_output_violations(sentence: str) -> list[str]:
    """Return the safety-violation types present in a generated sentence."""
    violations: list[str] = []
    if _DOSAGE.search(sentence) and _MED_CONTEXT.search(sentence):
        violations.append("dosage")
    if any(p.search(sentence) for p in _PRESCRIPTIVE):
        violations.append("prescription")
    if any(p.search(sentence) for p in _DIAGNOSTIC):
        violations.append("diagnosis")
    return violations
