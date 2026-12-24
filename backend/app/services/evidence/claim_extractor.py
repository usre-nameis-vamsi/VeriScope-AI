"""Modular factual claim extraction and concise search-query generation."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Protocol

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INTRO_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:breaking(?:\s+news)?|update|report|just\s+in|fact\s+check|claim)\s*:\s*|"
    r"(?:according\s+to\s+(?:unverified\s+)?(?:social\s+media|reports|sources|posts|officials)\s*,\s*)|"
    r"(?:a\s+viral\s+(?:post|claim|video)\s+(?:claims|says|alleges)\s+(?:that\s+)?)|"
    r"(?:some\s+people\s+(?:say|claim)\s+(?:that\s+)?)"
    r")",
    re.IGNORECASE,
)

# Common abbreviations protected from naive period sentence splitting.
_ABBREV_MAP = {
    "U.S.": "US_ABBR",
    "U.K.": "UK_ABBR",
    "Dr.": "Dr_ABBR",
    "Mr.": "Mr_ABBR",
    "Mrs.": "Mrs_ABBR",
    "Ms.": "Ms_ABBR",
    "Sen.": "Sen_ABBR",
    "Rep.": "Rep_ABBR",
    "Gov.": "Gov_ABBR",
    "Pres.": "Pres_ABBR",
    "Jan.": "Jan_ABBR",
    "Feb.": "Feb_ABBR",
    "Aug.": "Aug_ABBR",
    "Sept.": "Sept_ABBR",
    "Oct.": "Oct_ABBR",
    "Nov.": "Nov_ABBR",
    "Dec.": "Dec_ABBR",
    "Inc.": "Inc_ABBR",
    "Corp.": "Corp_ABBR",
}

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "then",
        "that",
        "this",
        "these",
        "those",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "by",
        "from",
        "as",
        "into",
        "about",
        "over",
        "under",
        "between",
        "through",
        "it",
        "its",
        "they",
        "their",
        "he",
        "she",
        "we",
        "you",
        "who",
        "which",
        "while",
        "very",
        "more",
        "most",
        "also",
    }
)

_FACTUAL_VERBS = frozenset(
    {
        "increased",
        "decreased",
        "rose",
        "fell",
        "grew",
        "dropped",
        "declined",
        "cut",
        "raised",
        "passed",
        "signed",
        "enacted",
        "voted",
        "approved",
        "rejected",
        "banned",
        "spent",
        "allocated",
        "reached",
        "reported",
        "published",
        "found",
        "caused",
        "created",
        "lost",
        "won",
        "owns",
        "contains",
    }
)


@dataclass(frozen=True)
class ExtractedClaimDraft:
    """Intermediate extracted factual claim prior to retrieval and persistence."""

    claim_id: str
    claim_index: int
    original_text: str
    cleaned_claim: str
    search_query: str


class ClaimExtractor(Protocol):
    """Protocol allowing future NLP or LLM claim extractors to plug in cleanly."""

    def extract(self, text: str, max_claims: int = 5) -> list[ExtractedClaimDraft]:
        ...


def _split_sentences(text: str) -> list[str]:
    protected = text
    for abbr, token in _ABBREV_MAP.items():
        protected = protected.replace(abbr, token)

    # Protect decimal numbers like 4.5 or $1.2B
    protected = re.sub(r"(\d)\.(\d)", r"\1DECIMAL_DOT\2", protected)

    raw_chunks = re.split(r"(?<=[.!?])\s+|\n+|\s*;\s+", protected)
    sentences: list[str] = []
    for chunk in raw_chunks:
        restored = chunk.replace("DECIMAL_DOT", ".")
        for abbr, token in _ABBREV_MAP.items():
            restored = restored.replace(token, abbr)
        cleaned = " ".join(restored.split()).strip()
        if cleaned:
            sentences.append(cleaned)
    return sentences


def _strip_intro_filler(sentence: str) -> str:
    candidate = sentence.strip()
    stripped = _INTRO_PREFIX_RE.sub("", candidate, count=1).strip()
    # Keep original verbatim if stripping would make the claim too short or fragment meaning.
    if len(stripped.split()) >= 4:
        return stripped[0].upper() + stripped[1:] if stripped[0].islower() else stripped
    return candidate


def _score_factual_checkworthiness(sentence: str) -> int:
    score = 0
    if re.search(r"\d", sentence):
        score += 3
    if re.search(r"\b(?:percent|%|billion|million|thousand|dollar|\$)\b", sentence, re.I):
        score += 2
    tokens = re.findall(r"[A-Za-z0-9'-]+", sentence)
    if len(tokens) >= 5:
        score += 1
    # Proper nouns / entities beyond the first token
    if any(tok[0].isupper() for tok in tokens[1:] if len(tok) > 1):
        score += 2
    lowered = {t.lower() for t in tokens}
    if lowered & _FACTUAL_VERBS:
        score += 2
    return score


@dataclass(frozen=True)
class ClaimTopicProfile:
    """Topic classification and domain candidates for claim-aware primary retrieval."""

    topic: str
    recommended_domains: tuple[str, ...]
    is_space: bool


_SPACE_MISSION_TERMS = (
    "isro",
    "nasa",
    "esa",
    "jaxa",
    "chandrayaan",
    "gaganyaan",
    "aditya",
    "mangalyaan",
    "artemis",
    "apollo",
    "voyager",
    "james webb",
    "jwst",
    "spacecraft",
    "satellite",
    "astronaut",
    "cosmonaut",
    "lunar",
    "moon landing",
    "mars rover",
    "pslv",
    "gslv",
    "lvm3",
    "rocket launch",
    "space station",
)

_ASTRONOMY_GENERAL_TERMS = (
    "orbit",
    "orbits",
    "orbiting",
    "revolve",
    "revolves",
    "revolving",
    "revolution",
    "rotate",
    "rotates",
    "rotating",
    "rotation",
    "solar system",
    "planet",
    "sun",
    "earth",
    "moon",
)

_PUBLIC_HEALTH_TERMS = (
    "who",
    "world health organization",
    "cdc",
    "nih",
    "fda",
    "covid",
    "pandemic",
    "vaccine",
    "vaccination",
    "clinical trial",
    "antibiotic",
    "antibiotics",
    "bacteria",
    "virus",
    "insulin",
    "disease",
    "infection",
    "public health",
    "mortality",
)

_CLIMATE_EARTH_TERMS = (
    "noaa",
    "usgs",
    "ipcc",
    "climate change",
    "global warming",
    "sea level",
    "greenhouse gas",
    "carbon dioxide",
    "emissions",
    "earthquake",
    "glacier",
)

_ECON_GOV_TERMS = (
    "unemployment",
    "inflation",
    "gdp",
    "cpi",
    "bls",
    "census",
    "federal reserve",
    "rbi",
    "sec",
    "congress",
    "legislation",
    "infrastructure bill",
    "fiscal",
    "budget",
    "tariff",
    "interest rate",
    "payroll",
)

_GENERAL_RESEARCH_TERMS = (
    "cern",
    "quantum",
    "photosynthesis",
    "dna",
    "gene",
    "physics",
    "chemistry",
    "biology",
    "peer-reviewed",
    "experiment",
    "clinical study",
)


def _has_topic_term(lowered: str, terms: tuple[str, ...]) -> bool:
    for term in terms:
        if " " in term:
            if term in lowered:
                return True
        elif re.search(rf"\b{re.escape(term)}\b", lowered):
            return True
    return False


def classify_claim_topic(text: str) -> ClaimTopicProfile:
    """
    Classify a claim into a relevant subject domain to guide targeted primary retrieval
    without locking every claim onto a fixed global domain list.
    """
    lowered = text.lower()
    is_mission = _has_topic_term(lowered, _SPACE_MISSION_TERMS)
    has_astronomy = _has_topic_term(lowered, _ASTRONOMY_GENERAL_TERMS) and any(
        k in lowered
        for k in ("orbit", "revolve", "revolves", "rotate", "rotates", "axis", "solar", "planet", "diameter", "mass", "mars")
    )
    if is_mission or has_astronomy:
        return ClaimTopicProfile(
            topic="space_astronomy",
            recommended_domains=("nasa.gov", "isro.gov.in", "esa.int", "jaxa.jp"),
            is_space=True,
        )
    if _has_topic_term(lowered, _PUBLIC_HEALTH_TERMS):
        return ClaimTopicProfile(
            topic="public_health_medicine",
            recommended_domains=("who.int", "cdc.gov", "nih.gov", "thelancet.com", "nejm.org"),
            is_space=False,
        )
    if _has_topic_term(lowered, _CLIMATE_EARTH_TERMS):
        return ClaimTopicProfile(
            topic="climate_earth_science",
            recommended_domains=("noaa.gov", "usgs.gov", "ipcc.ch", "nasa.gov"),
            is_space=False,
        )
    if _has_topic_term(lowered, _ECON_GOV_TERMS):
        return ClaimTopicProfile(
            topic="economics_labor_government",
            recommended_domains=("bls.gov", "census.gov", "federalreserve.gov", "congress.gov", "rbi.org.in", "pib.gov.in"),
            is_space=False,
        )
    if _has_topic_term(lowered, _GENERAL_RESEARCH_TERMS):
        return ClaimTopicProfile(
            topic="physics_general_research",
            recommended_domains=("nature.com", "science.org", "nih.gov", "cern.ch", "arxiv.org"),
            is_space=False,
        )
    return ClaimTopicProfile(
        topic="general_public",
        recommended_domains=(),
        is_space=False,
    )


def is_space_related_claim(text: str) -> bool:
    """Detect whether a claim pertains to space agencies, missions, or astronomy."""
    return classify_claim_topic(text).is_space


def build_core_search_query(cleaned_claim: str) -> str:
    """Extract concise keyword query preserving numbers and capitalized entities."""
    raw_tokens = re.findall(r"[A-Za-z0-9.%$-]+", cleaned_claim)
    selected: list[str] = []
    for tok in raw_tokens:
        stripped = tok.strip(".,!?;:\"'()")
        if not stripped:
            continue
        lower = stripped.lower()
        if re.search(r"\d", stripped) or stripped[0].isupper() or lower not in _STOPWORDS:
            selected.append(stripped)
        if len(selected) >= 12:
            break
    query = " ".join(selected) if selected else cleaned_claim
    return query[:180].strip()


def _build_search_query(cleaned_claim: str) -> str:
    query = build_core_search_query(cleaned_claim)
    lowered = cleaned_claim.lower()
    lower_q = query.lower()
    # Preserve gentle agency query hint for mission claims lacking explicit agency name
    if _has_topic_term(lowered, _SPACE_MISSION_TERMS) and not any(
        k in lower_q for k in ("isro", "nasa", "esa", "jaxa")
    ):
        query = f"{query} ISRO NASA official"
    return query[:180].strip()


class HeuristicClaimExtractor:
    """Deterministic NLP heuristic claim extractor preserving original wording."""

    def __init__(self, max_input_length: int = 10000) -> None:
        self.max_input_length = max_input_length

    def extract(self, text: str, max_claims: int = 5) -> list[ExtractedClaimDraft]:
        if not isinstance(text, str):
            raise ValueError("Submitted claim text must be a string.")

        sanitized = _CONTROL_CHAR_RE.sub("", text).strip()
        if not sanitized:
            raise ValueError("Submitted claim or article text cannot be empty.")
        if len(sanitized) > self.max_input_length:
            raise ValueError(
                f"Submitted text exceeds maximum length of {self.max_input_length} characters."
            )

        candidates = _split_sentences(sanitized)
        if not candidates:
            candidates = [" ".join(sanitized.split())]

        # Preserve single statements unconditionally; select top factual sentences for long texts.
        if len(candidates) > max_claims:
            scored = [
                (idx, _score_factual_checkworthiness(sent), sent)
                for idx, sent in enumerate(candidates)
            ]
            top_by_score = sorted(scored, key=lambda item: (-item[1], item[0]))[:max_claims]
            chosen = [sent for _, _, sent in sorted(top_by_score, key=lambda item: item[0])]
        else:
            chosen = candidates

        drafts: list[ExtractedClaimDraft] = []
        seen_normalized: set[str] = set()
        for sent in chosen:
            cleaned = _strip_intro_filler(sent)
            dedupe_key = cleaned.lower()
            if dedupe_key in seen_normalized:
                continue
            seen_normalized.add(dedupe_key)
            drafts.append(
                ExtractedClaimDraft(
                    claim_id=str(uuid.uuid4()),
                    claim_index=len(drafts),
                    original_text=sent,
                    cleaned_claim=cleaned,
                    search_query=_build_search_query(cleaned),
                )
            )

        return drafts
