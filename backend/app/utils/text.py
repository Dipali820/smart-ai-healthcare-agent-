"""Lightweight text utilities shared by the analysis and validation agents."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a about above after again against all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further had has
    have having he her here hers herself him himself his how i if in into is it its itself just like may
    me might more most must my myself no nor not now of off on once only or other our ours ourselves out
    over own same she should so some such than that the their theirs them themselves then there these
    they this those through to too under until up very was we were what when where which while who whom
    why will with would you your yours yourself yourselves also often include includes including other
    many much get gets help helps people person one two use used using""".split()
)

CITATION = re.compile(r"\[(\d{1,2})\]")
_WORD = re.compile(r"[a-z0-9]+")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(•\-*])|\n+")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_NEGATION_WORDS = frozenset({"not", "no", "never", "cannot", "cant", "dont", "doesnt", "isnt", "arent", "without", "none"})


def stem(word: str) -> str:
    """Very light stemming (prefix truncation) — robust and dependency-free."""
    return word[:6] if len(word) > 6 else word


def content_words(text: str) -> set[str]:
    """Stemmed, stopword-free tokens of ``text`` (citations removed)."""
    text = CITATION.sub(" ", text.lower().replace("'", ""))
    return {stem(w) for w in _WORD.findall(text) if w not in STOPWORDS and len(w) > 2}


def split_sentences(text: str) -> list[str]:
    """Split text into sentences/bullets; citation-only fragments join the previous sentence."""
    units: list[str] = []
    for raw in _SENTENCE_BOUNDARY.split(text):
        piece = _BULLET.sub("", raw).strip()
        if not piece:
            continue
        if CITATION.sub("", piece).strip(" .") == "" and units:
            units[-1] = f"{units[-1]} {piece}"
            continue
        units.append(piece)
    return units


def prose_sentences(text: str) -> list[str]:
    """Sentences of PDF-extracted prose: line wraps and bullet glyphs are not boundaries."""
    joined = re.sub(r"\s*[•▪●]\s*", ". ", " ".join(text.split()))
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", joined) if s.strip(" .")]


def citations_in(text: str) -> list[int]:
    """Citation numbers present in ``text`` in order of appearance (unique)."""
    return list(dict.fromkeys(int(n) for n in CITATION.findall(text)))


def overlap_ratio(claim: set[str], evidence: set[str]) -> float:
    """Share of claim words found in the evidence."""
    if not claim:
        return 1.0
    return len(claim & evidence) / len(claim)


def has_negation(text: str) -> bool:
    """True if the sentence contains a negation word."""
    words = set(_WORD.findall(text.lower().replace("'", "")))
    return bool(words & _NEGATION_WORDS)
