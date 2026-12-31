"""Modular factual claim extraction and concise search-query generation."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Literal, Protocol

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
    "Art.": "ART_ABBR",
    "Sec.": "SEC_ABBR",
    "No.": "NO_ABBR",
    "v.": "VS_ABBR",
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

_CONDITIONAL_START_RE = re.compile(
    r"^\s*(?:if|unless|when|whenever|provided\s+that|assuming\s+that|suppose)\b",
    re.IGNORECASE,
)
_MONTH_NAMES_RE = (
    r"january|jan|february|feb|march|mar|april|apr|may|june|jun|"
    r"july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec"
)
_COMPOUND_CLAUSE_SPLIT_RE = re.compile(
    r"(?:;\s+|,\s+(?:and|while|whereas|but)\s+|\s+(?:while|whereas)\s+|\s+and\s+(?=(?:the|a|an|[A-Z][a-z]+)\b))",
    re.IGNORECASE,
)
_COLLECTIVE_OR_ALTERNATIVE_RE = re.compile(
    r"\b(?:consists?\s+of|is\s+composed\s+of|comprises?|made\s+up\s+of|divided\s+into|"
    r"between\s+[^.,;!?]+\s+and\s+|both\s+[^.,;!?]+\s+and\s+|"
    r"either\s+[^.,;!?]+\s+or\s+|neither\s+[^.,;!?]+\s+nor\s+)\b",
    re.IGNORECASE,
)
_COMPONENT_FINITE_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|be|has|have|had|does|did|will|would|can|could|may|might|"
    r"orbit|orbits|orbited|revolve|revolves|revolved|rotate|rotates|rotated|spin|spins|spun|"
    r"launch|launches|launched|land|lands|landed|reach|reaches|reached|"
    r"declare|declares|declared|characterize|characterizes|characterized|"
    r"confirm|confirms|confirmed|report|reports|reported|announce|announces|announced|"
    r"rise|rises|rose|fall|falls|fell|increase|increases|increased|decrease|decreases|decreased|"
    r"grow|grows|grew|drop|drops|dropped|cut|cuts|enact|enacted|sign|signed|pass|passes|passed|"
    r"kill|kills|killed|prevent|prevents|prevented|cause|causes|caused|"
    r"contain|contains|contained|own|owns|owned|occur|occurs|occurred|"
    r"serve|serves|served|hold|holds|held|remain|remains|remained|rank|ranks|ranked|"
    r"exceed|exceeds|exceeded|win|wins|won|lose|loses|lost|stay|stays|stayed|"
    r"host|hosts|hosted|operate|operates|operated|maintain|maintains|maintained|"
    r"produce|produces|produced|generate|generates|generated|include|includes|included|"
    r"require|requires|required|use|uses|used|provide|provides|provided|"
    r"show|shows|showed|prove|proves|proved|support|supports|supported|"
    r"house|houses|housed|emit|emits|emitted|transmit|transmits|transmitted|"
    r"carry|carries|carried|circle|circles|circled|travel|travels|traveled|"
    r"move|moves|moved|border|borders|bordered|exist|exists|existed|"
    r"measure|measures|measured|weigh|weighs|weighed|abolish|abolishes|abolished|"
    r"eliminate|eliminates|eliminated|boil|boils|boiled|cure|cures|cured|"
    r"gain|gains|gained|locate|located|elect|elected|consist|consists|consisted)\b",
    re.IGNORECASE,
)
_COORDINATED_PREDICATE_VERB_LIST = (
    r"is|are|was|were|has|have|had|does|did|will|can|"
    r"orbits?|revolves?|rotates?|spins?|launches?|lands?|reaches?|"
    r"rises?|rose|falls?|fell|increases?|increased|decreases?|decreased|"
    r"contains?|includes?|provides?|causes?|prevents?|confirms?|reports?|"
    r"serves?|served|consists?|abolished|eliminated|supports?|contradicts?"
)
_COORDINATED_PREDICATE_RE = re.compile(
    rf"^(?P<subj>(?:The|A|An|[A-Z][a-zA-Z'-]*)(?:\s+(?:of|the|[A-Za-z0-9'-]+)){{0,5}})\s+"
    rf"(?P<vp1>(?:{_COORDINATED_PREDICATE_VERB_LIST})\b[^,;!?]{{6,}})\s+and\s+"
    rf"(?P<vp2>(?:{_COORDINATED_PREDICATE_VERB_LIST})\b[^,;!?]{{6,}})[.!?]?$",
    re.IGNORECASE,
)
_PART_STARTS_WITH_FINITE_RE = re.compile(
    rf"^\s*(?:{_COORDINATED_PREDICATE_VERB_LIST})\b",
    re.IGNORECASE,
)
_UNIT_OR_TIME_TAIL_RE = re.compile(
    rf"^(?:(?:{_MONTH_NAMES_RE})\.?\s+\d|\d+\s*(?:hours?|minutes?|seconds?|days?|years?|months?|percent|%))",
    re.IGNORECASE,
)


def split_compound_claim_components(claim_text: str, max_components: int = 4) -> list[str]:
    """
    Conservatively split a single compound sentence into independently verifiable factual assertions.

    Preserves shared subjects in coordinated-predicate sentences, never splits collective
    structures (e.g. 'consists of the Senate and the House of Representatives'), alternatives,
    conditionals, dates, multi-unit measurements, or dangling noun phrases without a subject+verb.
    Returns `[claim_text]` unchanged when not safely splittable.
    """
    cleaned = " ".join(claim_text.split()).strip()
    if not cleaned or _CONDITIONAL_START_RE.match(cleaned):
        return [cleaned] if cleaned else []
    if _COLLECTIVE_OR_ALTERNATIVE_RE.search(cleaned):
        return [cleaned]

    # Coordinated predicates sharing a grammatical subject ("Earth rotates ... and revolves ...")
    m_coord_pred = _COORDINATED_PREDICATE_RE.match(cleaned)
    if m_coord_pred:
        subj = m_coord_pred.group("subj").strip()
        vp1 = m_coord_pred.group("vp1").strip(" ,;")
        vp2 = m_coord_pred.group("vp2").strip(" ,;")
        if len(vp1.split()) >= 3 and len(vp2.split()) >= 3:
            c1 = f"{subj} {vp1}."
            c2 = f"{subj} {vp2}."
            return [c1, c2]

    # Protect multi-unit measurements like "365 days, 6 hours and 9 minutes"
    protected = re.sub(
        r"(\b\d+(?:\.\d+)?\s+(?:days?|hours?|minutes?|seconds?|years?|months?|km|meters?|miles?|percent|%)\s*),\s+(?=\d)",
        r"\1LIST_COMMA ",
        cleaned,
        flags=re.IGNORECASE,
    )
    protected = re.sub(
        r"(\b\d+(?:\.\d+)?\s+(?:days?|hours?|minutes?|seconds?|years?|months?))\s+and\s+(?=\d+\s+(?:days?|hours?|minutes?|seconds?|years?|months?)\b)",
        r"\1 LIST_AND ",
        protected,
        flags=re.IGNORECASE,
    )

    parts = [
        p.replace("LIST_COMMA", ",").replace("LIST_AND", "and").strip(" ,;")
        for p in _COMPOUND_CLAUSE_SPLIT_RE.split(protected)
    ]
    parts = [p for p in parts if p]
    if len(parts) < 2:
        return [cleaned]

    valid_parts: list[str] = []
    for part in parts:
        tokens = re.findall(r"[A-Za-z0-9'-]+", part)
        if len(tokens) < 4:
            return [cleaned]
        if _UNIT_OR_TIME_TAIL_RE.match(part):
            return [cleaned]
        if _CONDITIONAL_START_RE.match(part):
            return [cleaned]
        if _PART_STARTS_WITH_FINITE_RE.match(part):
            return [cleaned]
        m_verb = _COMPONENT_FINITE_VERB_RE.search(part)
        if not m_verb or m_verb.start() == 0:
            return [cleaned]
        # Ensure at least one subject word precedes the first finite verb
        subject_prefix = part[: m_verb.start()].strip()
        if len(re.findall(r"[A-Za-z0-9'-]+", subject_prefix)) < 1:
            return [cleaned]
        first_word = tokens[0].lower()
        if first_word in {"later", "also", "then", "eventually", "subsequently", "recently"}:
            return [cleaned]
        normalized_part = part[0].upper() + part[1:] if part[0].islower() else part
        if normalized_part[-1] not in ".!?":
            normalized_part += "."
        valid_parts.append(normalized_part)

    if len(valid_parts) < 2 or len(valid_parts) > max_components:
        return [cleaned]
    return valid_parts


@dataclass(frozen=True)
class ExtractedClaimDraft:
    """Intermediate extracted factual claim prior to retrieval and persistence."""

    claim_id: str
    claim_index: int
    original_text: str
    cleaned_claim: str
    search_query: str


@dataclass(frozen=True)
class SkippedClaimDraft:
    """Submitted statement intentionally skipped or omitted with explicit reason."""

    original_index: int
    original_text: str
    cleaned_claim: str
    status: Literal["skipped_duplicate", "skipped_limit_exceeded", "skipped_non_checkworthy"]
    reason: str


@dataclass(frozen=True)
class ExtractionCoverageResult:
    """Full claim extraction outcome including submitted, extracted, and skipped coverage counts."""

    claims: list[ExtractedClaimDraft]
    submitted_claim_count: int
    extracted_claim_count: int
    skipped_claims: list[SkippedClaimDraft]
    truncated: bool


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
    "pacific ocean",
    "atlantic ocean",
    "indian ocean",
    "arctic ocean",
    "largest ocean",
    "continent",
    "equator",
)

_GOV_LAW_HISTORY_TERMS = (
    "constitution",
    "congress",
    "senate",
    "house of representatives",
    "president",
    "presidential",
    "white house",
    "supreme court",
    "united states",
    "federal income tax",
    "income tax",
    "minimum wage",
    "national debt",
    "independence",
    "british rule",
    "four-year term",
    "elected for",
    "amendment",
    "legislation",
    "treaty",
    "states",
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
    "fiscal",
    "budget",
    "tariff",
    "interest rate",
    "payroll",
    "national debt",
    "minimum wage",
    "federal income tax",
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
    "boiling point",
    "water boils",
    "degrees celsius",
    "atmospheric pressure",
    "vacuum of space",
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
        for k in ("orbit", "revolve", "revolves", "rotate", "rotates", "axis", "solar", "planet", "diameter", "mass", "mars", "satellites", "moon")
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
    if _has_topic_term(lowered, _ECON_GOV_TERMS) and not _has_topic_term(lowered, ("constitution", "president", "congress", "independence")):
        if any(term in lowered for term in ("national debt", "federal debt", "public debt", "gross federal debt", "debt held by the public", "budget deficit", "fiscal deficit")):
            return ClaimTopicProfile(
                topic="economics_labor_government",
                recommended_domains=(
                    "fiscaldata.treasury.gov",
                    "treasury.gov",
                    "cbo.gov",
                    "gao.gov",
                    "bls.gov",
                    "federalreserve.gov",
                    "census.gov",
                ),
                is_space=False,
            )
        return ClaimTopicProfile(
            topic="economics_labor_government",
            recommended_domains=(
                "bls.gov",
                "census.gov",
                "federalreserve.gov",
                "treasury.gov",
                "fiscaldata.treasury.gov",
                "gao.gov",
                "cbo.gov",
                "dol.gov",
                "irs.gov",
                "rbi.org.in",
            ),
            is_space=False,
        )
    if _has_topic_term(lowered, _GOV_LAW_HISTORY_TERMS):
        return ClaimTopicProfile(
            topic="government_law_history",
            recommended_domains=(
                "archives.gov",
                "loc.gov",
                "congress.gov",
                "whitehouse.gov",
                "dol.gov",
                "irs.gov",
                "treasury.gov",
                "fiscaldata.treasury.gov",
                "gao.gov",
                "usa.gov",
            ),
            is_space=False,
        )
    if _has_topic_term(lowered, _CLIMATE_EARTH_TERMS):
        return ClaimTopicProfile(
            topic="climate_earth_geography",
            recommended_domains=("noaa.gov", "usgs.gov", "ipcc.ch", "nasa.gov", "britannica.com"),
            is_space=False,
        )
    if _has_topic_term(lowered, _GENERAL_RESEARCH_TERMS):
        return ClaimTopicProfile(
            topic="physics_general_research",
            recommended_domains=("nature.com", "science.org", "nist.gov", "nih.gov", "cern.ch", "nasa.gov"),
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

    def extract_with_coverage(
        self, text: str, max_claims: int = 10
    ) -> ExtractionCoverageResult:
        """
        Extract claims while preserving order and reporting every submitted, kept,
        duplicate, or limit-omitted statement without silent truncation.
        """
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

        submitted_count = len(candidates)
        skipped: list[SkippedClaimDraft] = []
        unique_candidates: list[tuple[int, str, str]] = []
        seen_normalized: set[str] = set()

        for orig_idx, sent in enumerate(candidates):
            cleaned = _strip_intro_filler(sent)
            dedupe_key = cleaned.lower()
            if dedupe_key in seen_normalized:
                skipped.append(
                    SkippedClaimDraft(
                        original_index=orig_idx,
                        original_text=sent,
                        cleaned_claim=cleaned,
                        status="skipped_duplicate",
                        reason="Duplicate of an earlier submitted statement in the same input.",
                    )
                )
                continue
            seen_normalized.add(dedupe_key)
            unique_candidates.append((orig_idx, sent, cleaned))

        truncated = len(unique_candidates) > max_claims
        if truncated:
            scored = [
                (orig_idx, _score_factual_checkworthiness(sent), sent, cleaned)
                for orig_idx, sent, cleaned in unique_candidates
            ]
            top_selected = sorted(scored, key=lambda item: (-item[1], item[0]))[:max_claims]
            kept_indices = {item[0] for item in top_selected}
            kept_candidates = [
                (orig_idx, sent, cleaned)
                for orig_idx, sent, cleaned in unique_candidates
                if orig_idx in kept_indices
            ]
            for orig_idx, sent, cleaned in unique_candidates:
                if orig_idx not in kept_indices:
                    skipped.append(
                        SkippedClaimDraft(
                            original_index=orig_idx,
                            original_text=sent,
                            cleaned_claim=cleaned,
                            status="skipped_limit_exceeded",
                            reason=(
                                f"Skipped because unique submitted statements ({len(unique_candidates)}) "
                                f"exceeded the per-request limit ({max_claims}). Submit remaining statements separately or in Evidence Batch mode."
                            ),
                        )
                    )
        else:
            kept_candidates = unique_candidates

        skipped.sort(key=lambda item: item.original_index)
        drafts = [
            ExtractedClaimDraft(
                claim_id=str(uuid.uuid4()),
                claim_index=idx,
                original_text=sent,
                cleaned_claim=cleaned,
                search_query=_build_search_query(cleaned),
            )
            for idx, (_, sent, cleaned) in enumerate(kept_candidates)
        ]
        return ExtractionCoverageResult(
            claims=drafts,
            submitted_claim_count=submitted_count,
            extracted_claim_count=len(drafts),
            skipped_claims=skipped,
            truncated=truncated,
        )

    def extract(self, text: str, max_claims: int = 10) -> list[ExtractedClaimDraft]:
        return self.extract_with_coverage(text, max_claims=max_claims).claims
